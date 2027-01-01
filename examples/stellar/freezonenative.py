#!/usr/bin/env python3
"""Native (NM-320) free-vertex zone renderer: freezoneint.py's model, run on the fx-7000G.

Reuses zonenative.py's LOG/EXP/MUL and frame primitives; doom/native.py's assembler.

ROM layout:
  SINT $0400 (1024 signed bytes), HTS $0300 (heights, 2 bytes each),
  VERTS $0600 (vertices, 4 bytes: x lo, x hi, y lo, y hi),
  SREC $8C00 (side records, 15 bytes each), ZB $8800 (zone-side lists),
  ZOFFS $8A00 (per zone: 2-byte offset into ZB), OUTSIDE $8B00 (1 bit per zone),
  POSE $8000 (px, py, a, eye: 2 bytes each, per frame), ZNZ / ZORD $8100 (per camera zone: the zones' order).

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
CB_LINT, CB_DROP, CB_STEP, CB_RISE, CB_FF2, CB_FF4, CB_FC3, CB_FC5 = 1, 2, 4, 8, 16, 32, 64, 128
# creases (freezoneedge.py's): the lintel's foot (far ceiling, slot 3; if below the eye), a drop's lip (own floor,
# slot 2), the step's top (far floor, slot 2; if above the eye), a rise's (own ceiling, slot 3); the fold bits' own
# floor (slot 2, or 4 under a step) and ceiling (3, or 5 under a lintel)
CRTAB = ((3, (3, 0)), (2, None), (2, (2, 1)), (3, None), (2, None), (4, None), (3, None), (5, None))   # per CB_ bit
F_SLOPE = 16                            # a line of the side's not level (its ends' heights differ): no depth profile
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
ARENA_END = 0x4800                      # end of window area (1664 bytes: nothing freed within a frame)
CW = 0x5A00                             # 2 bytes: current window pointer
NW = 0x5A02                             # 2 bytes: next (child) window pointer
WPT = 0x5A04                            # per depth: 2-byte window address (max 8 depths = 16 bytes)
ZCAM = 0x5A22                           # camera's zone (1 byte)
AWPT = 0x5588                           # arena write pointer (2 bytes) — next free in arena
WVIS = 0x558A                           # visited zone array (1 byte per zone, 0/1, max 40 zones)
MAXDEP = 8                              # a span this deep (openings it came through) opens no child
# Each zone walked once, over all its windows (freezonemerge.py), in a fixed order per camera zone (ZORD, built
# with the level: zone_orders). A zone's windows wait as a chain of blocks (n, the next block (0: none), n spans),
# the newest first. A window for a zone already walked this frame (the order wrong for this pose) restarts from it.
ZNZ, ZORD = 0x8100, 0x8102              # ROM: the number of zones; per camera zone a pointer to its order (all zones)
ZJF = 0x8080                            # ROM: per camera zone, 1: ZJOIN this frame's zones (join_zones), 0: not
JON = 0x5A54                            # this frame: ZJF of the camera's zone
ZH = 0x4870                             # per zone: 2 bytes, the chain of its waiting windows (bitmap pages' tails)
ZPO, ZPI = 0x4970, 0x49A0               # the order (RAM copy); per zone its index there
NZMAX = 40
SPNXT, SPDEP = 0x5A40, 0x5A42           # SPANS2: the next block (2 bytes); the current span's depth
ZP, ZRS, ZNP, ZCAP = 0x5A43, 0x5A44, 0x5A45, 0x5A46   # the zone loop: index in ZPO, restart there ($FF: none),
                                                      # the number of zones, visits left
ZPEND = 0x5A47                          # zones with windows waiting
# ZJOIN: a zone's spans, taken: one that ends at column k - 1 and one that starts at k, their top and bottom lines
# continuing each other (the same flags and slope, the first's line within JTOL at k of the second's value there),
# become one (the first extended; the second's lo $FF: empty; the shallower depth). They are windows split only
# where they came by different routes (openings that draw nothing: the same room cut into zones).
JCA, JCB, JV2 = 0x5A55, 0x5A56, 0x5A57  # ZJOIN: Q's line's c_a, c_b, v_b
JLS = 8                                 # ZJOIN: two lines' slopes (log2, 8.8) this close are one (rounding apart)
JL, JLMAX, JTOL = 0x4C70, 32, 2         # per span 4 bytes: its address, lo, hi + 1 (bitmap page tail); at most;
                                        # quarter pixels
LOAT = 0x4D70                           # per column (0 .. 96): 1 + the index in JL of a span starting there (0: none;
                                        # zero between visits)
JN, JI, JS, JP, JQ, JV, JZ = 0x5A48, 0x5A49, 0x5A52, 0x5A4B, 0x5A4D, 0x5A4F, 0x5A51   # count, left, I1 kept, P, Q,
                                                                                     # Q's v_a, the zone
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
SP_CB = 0x5AA7                          # 1 byte: the side's crease bits (SFACE byte 7: CB_*)
CRN, CRS, CRK = 0x40C8, 0x40C9, 0x40CF  # the opening's creases: count, their lines (SRCP slots, up to 6), the next
CAMK = 0x5AA6                           # 1 byte: the camera's angle (8-bit brads) - FAN (FRAME; SIDE's facing by angle)
FAN = 34                                # brads: a side's normal within FAN of the view direction faces away wherever
                                        # it is on screen (90 - 39 degrees, the half field of view, less a margin);
                                        # beyond 128 - FAN it faces the eye; between, its position decides
SP_G = 0x5AA8                           # 2 × 2 bytes: per end, LFOC - log z (SIDE: for its Ys)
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
EB2 = 0x5000                            # second edge buffer: 96 × 4 bytes (far ceiling, far floor; then L/S)
SVSC = 0x5A30                           # 2 bytes: SN_REG, CS_REG saved across EDGE (which uses $60..$63)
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
    runs = {fmt["sb"][FZ.SIDE_BYTES * g + 5] | fmt["sb"][FZ.SIDE_BYTES * g + 6] << 8 for g in range(len(fmt["sb"]) // FZ.SIDE_BYTES)}
    assert all(r < 0xFF for r in runs - {0xFFFF}), "a run id past a byte (WCORN keeps one)"
    nz = len(offs); assert nz <= NZMAX
    lists = ZORD + 2 * nz; tab, body = bytearray([nz, 0]), bytearray()
    for seq in zone_orders(zones, fmt, zb, offs):
        tab += (lists + len(body)).to_bytes(2, "little"); body += bytes(seq)
    assert lists + len(body) <= ZB
    chunks.append((ZNZ, bytes(tab + body)))
    assert ZJF + nz <= ZNZ
    jf = join_zones(nz, pkl_path)
    if os.environ.get("ZJOIN") in ("0", "1"): jf = [int(os.environ["ZJOIN"])] * len(jf)   # (measuring: off / on)
    chunks.append((ZJF, bytes(jf)))
    xs = sorted({int(x) for x, y in fmt["verts"]}); ys = sorted({int(y) for x, y in fmt["verts"]})
    assert len(xs) <= min(NXT, 64) and len(ys) <= min(NYT, 64), "too many distinct vertex coordinates"
    chunks.append((VXY, bytes(b for x, y in fmt["verts"] for b in (xs.index(int(x)), ys.index(int(y))))))
    chunks.append((XV, b"".join((v & 0xFFFF).to_bytes(2, "little") for v in xs)))
    chunks.append((YV, b"".join((v & 0xFFFF).to_bytes(2, "little") for v in ys)))
    return chunks, fmt, zb, offs, outside


def zone_orders(zones, fmt, zb, offs):
    """Per camera zone, every zone in the order to walk them: reverse post-order of a depth-first search from it
    through the openings facing its centroid, then the zones not reached. (Any order is correct: one wrong for a
    pose only walks a zone again.)"""
    sb, verts = fmt["sb"], fmt["verts"]
    def sides(zi):
        o = offs[zi]
        return [int.from_bytes(zb[o + 1 + 2 * i:o + 3 + 2 * i], "little") for i in range(zb[o])]
    out = []
    for z0 in range(len(offs)):
        poly = zones[z0]["poly"]
        cx = 16 * sum(x for x, y in poly) / len(poly); cy = 16 * sum(y for x, y in poly) / len(poly)
        seen, post = set(), []
        def dfs(zi):
            seen.add(zi)
            for g in sides(zi):
                b = sb[FZ.SIDE_BYTES * g:FZ.SIDE_BYTES * (g + 1)]
                k0, k1, far = b[0] | b[1] << 8, b[2] | b[3] << 8, b[4]
                if far == 0xFF or far in seen: continue
                (vx0, vy0), (vx1, vy1) = verts[k0], verts[k1]
                if (16 * (vx1 - vx0)) * (cy - 16 * vy0) - (16 * (vy1 - vy0)) * (cx - 16 * vx0) >= 0: dfs(far)
            post.append(zi)
        dfs(z0)
        out.append(list(reversed(post)) + [z for z in range(len(offs)) if z not in seen])
    return out


def join_zones(nz, pkl_path):
    """Per camera zone, 1: ZJOIN this frame's zones. The level's choice: joincam.json beside it (a list of camera
    zones), else none. (Joining pays only where a room cut into zones is seen through several of them; elsewhere
    its search costs more than it saves. A frame without it only misses joins: its pixels are as without.)"""
    try: cams = set(json.load(open(os.path.join(os.path.dirname(pkl_path), "joincam.json"))))
    except OSError: cams = set()
    return [int(z in cams) for z in range(nz)]


def face_bytes(fmt):
    """Per side, 8 bytes: the facing type and d (1/16 unit). A side faces the eye when the eye is on its inner
    (left) side; for a side along an axis that is one compare (freezoneint.py's test, exactly):
    0: along +x, py >= d; 1: along -x, py <= d; 2: along +y, px <= d; 3: along -y, px >= d (d = 16 y0 or 16 x0).
    4: any other direction (tested in view space after VERT).
    Then the inward normal's angle (8-bit brads, 0 along +y, clockwise: the camera's), the vertices k0, k1.
    Flags: F_LINTEL / F_STEP: an opening's far ceiling lower / far floor higher at an end; F_CREASE: a far floor
    lower, far ceiling higher or a fold bit (a crease without a face); F_SAME: the far lines are the own lines
    (every wall; an opening between equal heights): Y[2], Y[3] = Y[0], Y[1], and no far edges. F_SLOPE: a line
    not level (SIDE projects its ends' Ys, OWNL interpolates them; else DEPTH builds the lines from the depth)."""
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
        if any(h[i] != h[4 + i] for i in range(2 if b[4] == 0xFF else 4)): f |= F_SLOPE
        an = round(math.atan2(-dy, dx) / (2 * math.pi) * 256) % 256              # the normal toward its inside
        cb = 0
        if b[4] != 0xFF:                                                         # (end 0's heights)
            lint, step = f & F_LINTEL, f & F_STEP
            if lint and h[3] > h[0]: cb |= CB_LINT
            if not step and h[2] < h[0]: cb |= CB_DROP
            if step and h[2] < h[1]: cb |= CB_STEP
            if h[3] > h[1]: cb |= CB_RISE
            if run & 1: cb |= CB_FF4 if step else CB_FF2
            if run & 2: cb |= CB_FC5 if lint else CB_FC3
        assert bin(cb).count("1") <= CRK - CRS
        out += bytes([t, f]) + (int(d) & 0xFFFF).to_bytes(2, "little") + bytes([an, b[0], b[2], cb])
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
            ] + edge_tables()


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
    a.movrr(0x56, ANG); a.movrr(0x57, ANG + 1); a.shr16(0x56, 0x57, 2); a.sb(0x56, FAN); st8(a, 0x56, CAMK)
    a.rtn()


def _idx_times_4_b0(a, idx_b1, dst_lo, dst_hi):
    """Compute idx*4 → bank-0 dst_lo:dst_hi. idx_b1 is a bank-1 register."""
    a.movrr0(dst_lo, idx_b1); a.ld0(dst_hi, 0)
    # Shift left 2 via bank-1 bounce (biu/rou are bank-1)
    a.movrr(0x57, dst_lo); a.ld(0x58, 0)
    a.shl16(0x57, 0x58, 2)
    a.movrr0(dst_lo, 0x57); a.movrr0(dst_hi, 0x58)


def _ent_ir0(a, r, base, n):
    """I0 = base + 2^n r (base page-aligned; r bank-1, destroyed; $57 too): BYU clears the carry, then n rotates
    of the pair, the page added."""
    assert base & 0xFF == 0 and r != 0x57
    a.byu(0x57)
    for _ in range(n): a.rou(r); a.rou(0x57)
    a.sb(0x57, 0x100 - (base >> 8)); a.movrr0(0x38, r); b1(a, 0x78, 0x57)


def _lh_ir0(a, idx_b1, off=0):
    """I0 = LH + 4 idx + off: LH is page-aligned and holds at most 16 heights (LH + 4 n <= VCACHE), so one page.
    idx (bank 1) is shifted in place."""
    assert LH & 0xFF == 0 and VCACHE - LH <= 0x100
    a.biu(idx_b1); a.biu(idx_b1)                               # (in place: every caller's index is a fresh copy)
    if off: a.sb(idx_b1, (256 - off) & 0xFF)
    a.movrr0(0x38, idx_b1); a.ld(0x78, LH >> 8)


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


def _vbase(a):
    """I0 = VCACHE + 4 VIDX (computed in bank-1 $56:$57)."""
    sk = L("vb")
    b1(a, 0x56, VIDX); a.ld(0x57, 0); a.shl16(0x56, 0x57, 2)
    assert VCACHE & 0xFF                                    # (SB 0 never borrows: the add below needs lo != 0)
    a.sb(0x56, 0x100 - (VCACHE & 0xFF)); a.jmp(sk, cc="C"); a.sb(0x57, 0xFF); a.label(sk)
    a.sb(0x57, 0x100 - (VCACHE >> 8))
    set_ireg(a, 0, 0x56, 0x57)


def emit_vert(a):
    """VERT: project vertex VIDX → CRES, ZRES. Uses VCACHE (z's high byte $80: not yet this frame)."""
    a.label("VERT")
    miss = L("vc_miss")
    _vbase(a); a.ldm(CRES, ZRES + 1, ireg=0, bank1=True)      # c, z (if cached)
    b1(a, 0x56, ZRES + 1); a.xr(0x56, 0x80); a.jmp(miss, cc="NZ", neg=True)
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
    _vbase(a); a.sbw(0, 1); a.stm(CRES, ZRES + 1, ireg=0, bank1=True)   # the cache entry (stm pre-increments)
    a.rtn()


def emit_cterm(a):
    """XTERM / YTERM: bank-1 $4E = a distinct x (y) index → its entry in XT (YT), at bank-0 $2C:$2D: d = 16 v - px (py),
    then d cs, d sn (x) or d sn, d cs (y), 24-bit, by two MULs the first time in the frame."""
    for name, ram, rom, preg, t1, t2 in (("XTERM", XT, XV, PX, CS_REG, SN_REG), ("YTERM", YT, YV, PY, SN_REG, CS_REG)):
        a.label(name)
        ck = L("cta")                                     # the entry, ram + 8 index, in bank-1 $54:$55 (aligned with
        b1(a, 0x54, 0x4E); a.ld(0x55, 0); a.shl16(0x54, 0x55, 3)   # the caller's b0 $2C:$2D)
        if ram & 0xFF: a.sb(0x54, 0x100 - (ram & 0xFF)); a.jmp(ck, cc="C"); a.sb(0x55, 0xFF)   # (lo 0: no add: SB 0
        a.label(ck); a.sb(0x55, 0x100 - (ram >> 8))                                         # never borrows)
        a.movrr0(0x2C, 0x54); a.movrr0(0x2D, 0x55)
        set_ireg(a, 0, 0x54, 0x55); a.adw(0, 6); a.ldm(0x48, 0x48, ireg=0, bank1=True)   # its byte 6: $80 not yet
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
        if TRUNC16: a.an(0x48, 0x80); a.an(0x4B, 0x80)                          # (TRUNC16: 16-bit products: >> 7 each)
        a.ld(0x4E, 0); a.ld(0x4F, 0)                                             # valid
        _set_ir0(a, 0x2C, 0x2D); a.sbw(0, 1); a.stm(0x48, 0x4F, ireg=0, bank1=True)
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

    a.label("SD_FACE")                                      # (profiling)
    # --- 1. Facing, from SFACE alone (type, flags, d, normal angle, k0, k1): the angle first (one subtract): within
    #     FAN of the view direction → away; past 128 - FAN → facing; between, an axis side's position (one compare;
    #     any other side: the X order, later). The side record (far, run, heights) only once needed: SDREST. ---
    b1(a, 0x56, SIDX); _ent_ir0(a, 0x56, SFACE, 3)                       # SFACE + 8 SIDX
    a.ldm(0x48, 0x4F, ireg=0, bank1=True)                                  # type, flags, d, angle, k0, k1, creases
    fdone = L("fd")
    ld8(a, 0x56, CAMK); a.movrr0(0x1C, 0x56); a.subrr(0x4C, 0x1C)        # e = angle - camera + FAN
    b1(a, 0x56, 0x4C); a.sb(0x56, 2 * FAN + 1); a.jmp(fail, cc="C")      # e <= 2 FAN: away
    b1(a, 0x56, 0x4C); a.sb(0x56, 128); a.sb(0x56, 2 * FAN + 1); a.jmp(fdone, cc="C")   # facing
    for t, (v, sense) in enumerate([(PY, +1), (PY, -1), (PX, -1), (PX, +1)]):
        nt = L("ft")
        b1(a, 0x56, 0x48); a.xr(0x56, t); a.jmp(nt, cc="NZ")
        r = 0x50 | (v & 7)
        if sense > 0:                                                     # v - d >= 0
            a.movrr(r, v); a.movrr(r + 1, v + 1); a.movrr0(0x18 | (v & 7), 0x4A); a.movrr0(0x19 | (v & 7), 0x4B)
            a.subm(r, 0x18 | (v & 7), 2)
        else:                                                             # d - v >= 0
            b1(a, r, 0x4A); b1(a, r + 1, 0x4B); a.subm(r, v, 2)
        a.bit_i(r + 1, 0x80); a.jmp(fail, cc="NZ", neg=True); a.jmp(fdone)
        a.label(nt)
    a.label(fdone)
    a.ldw(0, SP_FT - 1); a.stm(0x48, 0x49, ireg=0, bank1=True)          # type, flags
    st8(a, 0x4D, SP_K0); st8(a, 0x4E, SP_K1); st8(a, 0x4F, SP_CB)
    a.ld(0x48, 0); a.ld(0x49, 0); st_ptr(a, 0x48, SP_CL); st8(a, 0x48, SP_HP)   # unclipped; SP_H not built

    # --- 1c. Fast: both ends simply in front (SDVX: z >= NEAR, |c| >> 3 < z) → their X, log z (VX) and straight
    #     to the columns and the window: no FV (the X order is the facing: a reversed side has no columns), no
    #     near test, no GUARD. Else the full path.
    a.label("SD_FAST")
    full = L("sfu")
    for e in (0, 1):
        ld8(a, 0x48, SP_K1 if e else SP_K0); a.cal("SDVX"); a.jmp(full, cc="C")
        a.ld(0x42, LFOC & 0xFF); a.ld(0x43, LFOC >> 8); a.movrr0(0x02, 0x4A); a.movrr0(0x03, 0x4B); a.subm(0x42, 0x02, 2)
        st_ptr(a, 0x42, SP_G + 2 * e); st_ptr(a, 0x48, SP_X0 if e else SP_X1)    # (end e → slot 1 - e)
    a.jmp("SD_COLS")
    a.label(full)

    a.label("SD_VERT")                                      # (profiling)
    # --- 2. Project endpoints via VERT ---
    ld8(a, 0x48, SP_K0); b1(a, VIDX, 0x48)               # VIDX = k0 (SD_FAST may have used b0 $0C)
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

    # --- 5. Each end's X (an unclipped end: its vertex's, from VX; clipped: LOG z, PROJX) and LFOC - log z (SP_G)
    for e in (0, 1):
        slow, done, xs = L("ps"), L("pd"), L("px")
        a.label(f"SD_X{e}")                                # (profiling: end e's X, from VX or computed)
        ld8(a, 0x56, SP_CL + e); a.an(0x56, 0xFF); a.jmp(slow, cc="NZ")
        ld8(a, 0x48, SP_K1 if e else SP_K0)
        _idx_times_4_b0(a, 0x48, 0x1E, 0x1F); a.ad(0x1F, VX >> 8); mov16(a, 0x2C, 0x1E)
        _set_ir0(a, 0x1E, 0x1F); a.ldm(0x48, 0x4B, ireg=0, bank1=True)   # X, log z
        miss = L("pm"); b1(a, 0x56, 0x4B); a.xr(0x56, 0x80); a.jmp(miss, cc="NZ", neg=True)
        a.ld(0x42, LFOC & 0xFF); a.ld(0x43, LFOC >> 8); a.movrr0(0x02, 0x4A); a.movrr0(0x03, 0x4B)
        a.subm(0x42, 0x02, 2)                              # $42,$43 = LFOC - lz
        a.movrr0(0x00, 0x48); a.movrr0(0x01, 0x49); a.jmp(xs)
        a.label(miss)
        a.ldw(0, SP_CZ + 4 * e + 2); _load16_ir0(a, 0x00, 0x01); a.cal("LOG")
        a.movrr(0x4C, 0x02); a.movrr(0x4D, 0x03)
        a.ld(0x42, LFOC & 0xFF); a.ld(0x43, LFOC >> 8); a.subm(0x42, 0x02, 2)
        a.ldw(0, SP_CZ + 4 * e); _load16_ir0(a, 0x00, 0x01); a.cal("PROJX")
        _set_ir0(a, 0x2C, 0x2D); a.sbw(0, 1)
        a.movrr(0x48, 0x00); a.movrr(0x49, 0x01); b1(a, 0x4A, 0x4C); b1(a, 0x4B, 0x4D)
        a.stm(0x48, 0x4B, ireg=0, bank1=True)              # VX: X, log z
        a.jmp(xs)
        a.label(slow); a.label(f"SD_C{e}")                 # (profiling: end e clipped)
        a.ldw(0, SP_CZ + 4 * e + 2); _load16_ir0(a, 0x00, 0x01); a.cal("LOG")
        a.ld(0x42, LFOC & 0xFF); a.ld(0x43, LFOC >> 8); a.subm(0x42, 0x02, 2)   # $42,$43 = LFOC - lz
        a.ldw(0, SP_CZ + 4 * e); _load16_ir0(a, 0x00, 0x01); a.cal("PROJX")
        a.label(xs)
        a.ldw(2, (SP_X0 if e else SP_X1) - 1); _store16_iz(a, 0x00, 0x01)   # (end e → slot 1 - e)
        st_ptr(a, 0x42, SP_G + 2 * e)

    # --- 7. (No swap: a side facing the eye projects right to left, so end 0 went to slot 1 and end 1 to slot 0;
    #     the rare reversed one, edge-on, has no columns: the column test below rejects it.) ---
    a.label("SD_COLS")                                      # (profiling)
    # --- 8. Columns: those whose centre 16k+8 lies in [X0, X1), on screen; none → reject ---
    a.ldw(0, SP_X0); a.ldm(0x50, 0x53, ireg=0, bank1=True)                # X0, X1
    h1, neg0, kd, sk, sk2, cap, ok = L("sc1"), L("scn"), L("sck"), L("scs"), L("sct"), L("scc"), L("sco")
    a.bit_i(0x53, 0x80); a.jmp(fail, cc="NZ", neg=True)                  # X1 < 0
    b1(a, 0x56, 0x53); a.an(0x56, 0xFF); a.jmp(h1, cc="NZ")
    b1(a, 0x56, 0x52); a.sb(0x56, 9); a.jmp(fail, cc="C")                # X1 < 9: last centre left of the screen
    a.label(h1)
    a.bit_i(0x51, 0x80); a.jmp(neg0, cc="NZ", neg=True)                 # X0 < 0: k_lo = 0
    a.ld0(0x18, (16 * FI.W - 7) & 0xFF); a.ld0(0x19, (16 * FI.W - 7) >> 8)
    a.tsbm(0x50, 0x18, 2); a.jmp(fail, cc="C", neg=True)                 # X0 >= 1529: first centre right of it
    b1(a, 0x56, 0x50); b1(a, 0x57, 0x51); a.sb(0x56, 256 - 7); a.jmp(sk, cc="C"); a.sb(0x57, 0xFF); a.label(sk)
    a.shr16(0x56, 0x57, 4); b1(a, 0x48, 0x56); a.jmp(kd)                 # k_lo = (X0 + 7) >> 4 (<= 95)
    a.label(neg0); a.ld(0x48, 0)
    a.label(kd)
    b1(a, 0x56, 0x52); b1(a, 0x57, 0x53); a.sb(0x56, 9); a.jmp(sk2, cc="C", neg=True); a.sb(0x57, 1); a.label(sk2)
    a.shr16(0x56, 0x57, 4); b1(a, 0x49, 0x56)                            # k_hi = (X1 - 9) >> 4, at most 95
    a.an(0x57, 0xFF); a.jmp(cap, cc="NZ")
    b1(a, 0x58, 0x56); a.sb(0x58, FI.W); a.jmp(ok, cc="C")
    a.label(cap); a.ld(0x49, FI.W - 1)
    a.label(ok)
    b1(a, 0x56, 0x49); a.movrr0(0x1C, 0x48); a.subrr(0x56, 0x1C); a.jmp(fail, cc="C")   # k_hi < k_lo: between centres
    st_ptr(a, 0x48, SP_KC)                                               # (for DRAWSIDE, DRAWPORTAL, WALK)

    # --- 9. No window span overlaps k_lo .. k_hi → nothing to draw: reject (before any Y) ---
    a.label("SD_WIN")                                       # (profiling)
    hit, lp, blk = L("swh"), L("swl"), L("swb")
    ld_ptr(a, 0x56, CW)
    a.label(blk)
    set_ireg(a, 0, 0x56, 0x57); a.ldm(0x4A, 0x4C, ireg=0, bank1=True)   # n, the next block
    a.label(lp)
    a.ldm(0x4D, 0x4E, ireg=0, bank1=True); a.adw(0, WSPAN - 2)                 # lo, hi
    sk = L("sws")
    a.movrr0(0x1C, 0x4D); b1(a, 0x56, 0x49); a.subrr(0x56, 0x1C); a.jmp(sk, cc="C")   # k_hi < lo
    a.movrr0(0x1C, 0x48); b1(a, 0x56, 0x4E); a.subrr(0x56, 0x1C); a.jmp(hit, cc="C", neg=True)   # hi >= k_lo
    a.label(sk); a.sb(0x4A, 1); a.jmp(lp, cc="NZ")
    b1(a, 0x56, 0x4B); b1(a, 0x57, 0x4C); a.an(0x57, 0xFF); a.jmp(blk, cc="NZ")   # (blocks are in RAM: hi > 0)
    a.jmp(fail)
    a.label(hit)
    rd = L("srd"); ld8(a, 0x56, SP_HP); a.an(0x56, 0xFF); a.jmp(rd, cc="NZ"); a.cal("SDREST"); a.label(rd)   # (HPREP read it)

    # --- 10. A side with a line not level (F_SLOPE): each end's Y[4]: an unclipped end, each one EXP from LH;
    #     clipped, PROJY of SP_H. (Any other: DEPTH builds its lines from the depth alone.)
    lvl = L("sdl"); ld8(a, 0x56, SP_FF); a.an(0x56, F_SLOPE); a.jmp(lvl, cc="NZ", neg=True)
    for e in (0, 1):
        slow, done = L("ys"), L("yd")
        ld_ptr(a, 0x42, SP_G + 2 * e)
        a.label(f"SD_Y{e}")                                # (profiling: end e's Ys)
        ld8(a, 0x56, SP_CL + e); a.an(0x56, 0xFF); a.jmp(slow, cc="NZ")
        a.ldw(1, SP_HTS + 4 * e); a.ldw(2, SP_Y0 + 8 * (1 - e) - 1)
        ydone = L("yd")
        for i in range(4):
            if i == 2:                                     # F_SAME: the far lines are the own lines
                yf = L("yf"); ld8(a, 0x56, SP_FF); a.an(0x56, F_SAME); a.jmp(yf, cc="NZ", neg=True)
                for r in (0x6C, 0x6D, 0x6E, 0x6F): a.st_inc(r, 2)
                a.jmp(ydone); a.label(yf)
            a.ldm(0x4E, 0x4E, ireg=1, bank1=True)          # height index
            _lh_ir0(a, 0x4E)
            a.ldm(0x48, 0x4A, ireg=0, bank1=True)          # log|E - 16 h|, sign
            a.movrr0(0x02, 0x48); a.movrr0(0x03, 0x49); a.addm0(0x02, 0x42, 2); b1(a, 0x5F, 0x4A)
            a.cal("PROJYE")
            _store16_iz(a, 0x00, 0x01)
            if i < 2: a.movrr(0x6C + 2 * i, 0x00); a.movrr(0x6D + 2 * i, 0x01)
        a.label(ydone); a.jmp(done)
        a.label(slow)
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
    a.label(lvl)

    # Visible — set carry
    a.stc()
    a.rtn()

    # Reject
    a.label(fail); a.label("SD_FAIL")
    a.clc()
    a.rtn()


def emit_sdvx(a):
    """SDVX: vertex bank-1 $48 → $48:$49 = its X, $4A:$4B = log z (from VX; projected and cached now if not yet
    this frame), carry clear. Carry set: it needs clipping (z < NEAR, or |c| >> 3 >= z: GUARD's full clip)."""
    a.label("SDVX")
    b1(a, VIDX, 0x48); _ent_ir0(a, 0x48, VX, 2)                           # VX + 4 k
    a.ldm(0x48, 0x4B, ireg=0, bank1=True)                                  # X, log z
    miss, clip, nz, ps = L("svm"), L("svc"), L("svz"), L("svp")
    b1(a, 0x56, 0x4B); a.xr(0x56, 0x80); a.jmp(miss, cc="NZ", neg=True)
    a.clc(); a.rtn()
    a.label(miss)
    a.cal("VERT")                                                         # c, z (VCACHE)
    b1(a, 0x56, ZRES + 1); a.an(0x56, 0x80); a.jmp(clip, cc="NZ")         # z < 0
    b1(a, 0x56, ZRES + 1); a.an(0x56, 0xFF); a.jmp(nz, cc="NZ")
    b1(a, 0x56, ZRES); a.sb(0x56, FI.NEAR); a.jmp(clip, cc="C")           # z < NEAR
    a.label(nz)
    a.movrr0(0x00, CRES); a.movrr0(0x01, CRES + 1); a.movrr0(0x18, ZRES); a.movrr0(0x19, ZRES + 1)
    N.isneg(a, 0x00); a.jmp(ps, cc="NZ", neg=True); N.neg16(a, 0x00); a.label(ps)
    a.movrr(0x48, 0x00); a.movrr(0x49, 0x01)
    for _ in range(3): a.clc(); a.rod(0x49); a.rod(0x48)                  # |c| >> 3
    a.tsbm(0x48, 0x18, 2); a.jmp(clip, cc="C", neg=True)                  # >= z
    a.movrr0(0x00, ZRES); a.movrr0(0x01, ZRES + 1); a.cal("LOG"); a.movrr(0x4A, 0x02); a.movrr(0x4B, 0x03)
    a.ld(0x42, LFOC & 0xFF); a.ld(0x43, LFOC >> 8); a.subm(0x42, 0x02, 2)   # LFOC - lz (PROJX's)
    a.movrr0(0x00, CRES); a.movrr0(0x01, CRES + 1); a.cal("PROJX"); a.movrr(0x48, 0x00); a.movrr(0x49, 0x01)
    b1(a, 0x56, VIDX); _ent_ir0(a, 0x56, VX, 2); a.sbw(0, 1)
    a.stm(0x48, 0x4B, ireg=0, bank1=True)                                 # VX: X, log z
    a.clc(); a.rtn()
    a.label(clip); a.stc(scratch=0x57); a.rtn()


def emit_sdrest(a):
    """SDREST: side SIDX's record (SREC + 15 SIDX) past its vertices: far, run, heights → SP_FAR .. SP_HTS + 7."""
    a.label("SDREST")
    a.movrr0(0x1E, SIDX); a.ld0(0x1F, 0)
    mov16(a, 0x28, 0x1E)
    _mul15_b0(a, 0x28, 0x1E)                               # $28:$29 = 15*SIDX
    a.ad(0x29, SREC >> 8)
    _set_ir0(a, 0x28, 0x29)
    a.ldm(0x48, 0x4B, ireg=0, bank1=True); a.ldm(0x4C, 0x4F, ireg=0, bank1=True); a.ldm(0x50, 0x56, ireg=0, bank1=True)
    a.ldw(0, SP_FAR - 1); a.stm(0x4C, 0x4F, ireg=0, bank1=True); a.stm(0x50, 0x56, ireg=0, bank1=True)
    a.rtn()


def emit_creases(a, b, c):
    """CRLIST (a): the opening's creases from SP_CB (CRT per bit): their lines (SRCP slots) → CRS, CRN; the lintel's
    foot only if the far ceiling is below the eye, the step's top only if the far floor is above it (a level line
    keeps its side of the screen's middle). CREASES (b): those whose line, at the piece's middle, is within the
    window's (T <= v < B) dotted over PCA .. PCB. CRDOT (c): line bank-1 $5C from PV to PW, stepped in 16.8, a pixel
    (two BT toggles) on each even column."""
    a.label("CRLIST")
    lp, nx, ok = L("cll"), L("cln"), L("clo")
    a.ld(0x48, 0); ld8(a, 0x49, SP_CB); a.ldw(1, CRT); a.ldw(2, CRS - 1)
    a.label(lp)
    a.ldm(0x4A, 0x4C, ireg=1, bank1=True)                     # slot, height index, sign
    a.clc(); a.rod(0x49); a.jmp(nx, cc="C", neg=True)        # (the bit, out of bit 0; shr would clear C)
    b1(a, 0x56, 0x4B); a.xr(0x56, 0xFF); a.jmp(ok, cc="NZ", neg=True)
    a.movrr0(0x1E, 0x4B); a.ld0(0x1F, SP_HTS >> 8); a.ad(0x1E, SP_HTS & 0xFF)
    _set_ir0(a, 0x1E, 0x1F); a.ldm(0x4E, 0x4E, ireg=0, bank1=True)
    _lh_ir0(a, 0x4E, 2); a.ldm(0x4E, 0x4E, ireg=0, bank1=True)       # E - 16 h < 0
    a.movrr0(0x1C, 0x4C); a.xorrr(0x4E, 0x1C); a.jmp(nx, cc="NZ")
    a.label(ok); a.st_inc(0x4A, 2); a.sb(0x48, 0xFF)
    a.label(nx); a.an(0x49, 0xFF); a.jmp(lp, cc="NZ")
    st8(a, 0x48, CRN); a.rtn()

    def vsum(a, l, dst):                                       # bank-1 dst (low 3 bits 4) = PV[l] + PW[l] (l: a bank-1
        if isinstance(l, tuple): a.ld0(0x14, 2 * l[0])         # register, or (a line,)). Uses I0, $4C, $4D, $56, b0 $0C,
        else: b1(a, 0x56, l); a.biu(0x56); a.movrr0(0x14, 0x56)    # $0D, $14
        a.ldw(0, PV); a.ldm_ro(dst, 0x14, 2); a.ldw(0, PW); a.ldm_ro(0x4C, 0x14, 2)
        a.movrr0(0x0C, 0x4C); a.movrr0(0x0D, 0x4D); a.addm(dst, 0x0C, 2)
    b.label("CREASES")                                         # (sums of the two ends: twice the middle; signed, compared
    lp, nx = L("crl"), L("crn")                                # unsigned with their tops flipped)
    for ln, d in ((0, 0x2C), (1, 0x24)):                       # T's, B's: b0 $2C:$2D, $24:$25 (kept over CRDOT)
        vsum(b, (ln,), 0x54); b.xr(0x55, 0x80); b.movrr0(d, 0x54); b.movrr0(d + 1, 0x55)
    b.ld(0x48, 0); st8(b, 0x48, CRK)
    b.label(lp)
    ld8(b, 0x56, CRK); b.movrr0(0x06, 0x56); b.ldw(0, CRS); b.ld_ro(0x5C, 0x06, ireg=0)
    vsum(b, 0x5C, 0x54); b.xr(0x55, 0x80)
    b.tsbm(0x54, 0x2C, 2); b.jmp(nx, cc="C")                   # v < T, v >= B: not this piece
    b.tsbm(0x54, 0x24, 2); b.jmp(nx, cc="C", neg=True)
    b.cal("CRDOT")
    b.label(nx)
    ld8(b, 0x56, CRK); b.sb(0x56, 0xFF); st8(b, 0x56, CRK)
    ld8(b, 0x57, CRN); b.movrr0(0x1C, 0x57); b.subrr(0x56, 0x1C); b.jmp(lp, cc="C")
    b.rtn()

    c.label("CRDOT")
    zs, odd, lpd, cap, rw = L("cdz"), L("cdo"), L("cdl"), L("cdc"), L("cdr")
    _ldv(c, PV, 0x5C, 0x20); _ldv(c, PW, 0x5C, 0x22)          # v_a, v_b
    c.movrr(0x49, 0x20); c.movrr(0x4A, 0x21); c.ld(0x48, 0)  # acc (16.8) = v_a
    ld8(c, 0x4C, PCA); ld8(c, 0x4D, PCB)
    b1(c, 0x4B, 0x4D); c.movrr0(0x1C, 0x4C); c.subrr(0x4B, 0x1C)                       # n = PCB - PCA
    c.cal("ADIF"); b1(c, 0x4F, 0x5D)                           # |v_b - v_a|, rising
    c.ld0(0x00, 0); c.ld0(0x01, 0)
    c.an(0x4B, 0xFF); c.jmp(zs, cc="NZ", neg=True)
    b1(c, 0x56, 0x50); c.movrr0(0x1C, 0x51); c.orrr(0x56, 0x1C); c.jmp(zs, cc="NZ", neg=True)
    c.movrr0(0x00, 0x50); c.movrr0(0x01, 0x51); c.cal("LOG"); c.ad(0x03, 8)          # log (|d| 256)
    _logk(c, 0x4B); c.subm0(0x02, 0x62, 2); c.cal("EXP")                             # step = |d| 256 / n (8.8)
    c.label(zs); c.ld0(0x02, 0)                                # step: b0 $00 (fraction), $01, $02
    b1(c, 0x56, 0x4C); c.an(0x56, 1); c.jmp(odd, cc="NZ", neg=True)
    c.cal("CRACC"); c.sb(0x4C, 0xFF)                           # an odd first column: start one on
    c.label(odd)
    c.movrr(0x50, 0x00); c.movrr(0x51, 0x01); c.ld(0x52, 0); c.biu(0x50); c.rou(0x51); c.rou(0x52)
    c.movrr0(0x00, 0x50); c.movrr0(0x01, 0x51); c.movrr0(0x02, 0x52)                  # 2 steps
    c.label(lpd)
    b1(c, 0x56, 0x4D); c.movrr0(0x1C, 0x4C); c.subrr(0x56, 0x1C); c.jmp("RT_x", cc="C")   # past PCB
    c.ld(0x58, 0); c.bit_i(0x4A, 0x80); c.jmp(rw, cc="NZ", neg=True)                  # v < 0: row 0
    c.ld(0x58, FI.H - 1); b1(c, 0x56, 0x4A); c.an(0x56, 0xFF); c.jmp(rw, cc="NZ")     # v >= 256: the last
    b1(c, 0x58, 0x49); c.sb(0x58, 0xFE); c.jmp(cap, cc="C", neg=True); c.shr(0x58, 2); c.jmp(rw)
    c.label(cap); c.ld(0x58, FI.H - 1)
    c.label(rw)
    b1(c, 0x74, 0x4C); c.cal("BT"); c.sb(0x74, 0xFF); c.cal("BT")
    c.cal("CRACC"); c.sb(0x4C, 0xFE); c.jmp(lpd)
    c.label("CRACC")                                           # acc +- step (rising: +)
    s_ = L("cda"); c.an(0x4F, 0xFF); c.jmp(s_, cc="NZ", neg=True); c.addm(0x48, 0x00, 3); c.rtn()
    c.label(s_); c.subm(0x48, 0x00, 3); c.rtn()


def emit_nclip(a):
    """HPREP: SP_H[j] = 16 HTS[SP_HTS[j]], j = 0..7.
    LRP: bank-0 $10:$11 += ($12:$13 - $10:$11) f, f from LTF (log2, 8.8) and LTS (its sign), by LOG/EXP.
    NCL0 / NCL1: the end nearer than NEAR moves to z = NEAR along the side: c and its four 16 h by
    (NEAR - z_e) / (z_o - z_e), as freezoneint.py's project()."""
    a.label("HPREP")
    hgo = L("hg"); ld8(a, 0x56, SP_HP); a.an(0x56, 0xFF); a.jmp(hgo, cc="NZ", neg=True); a.rtn()
    a.label(hgo); a.ld(0x56, 1); st8(a, 0x56, SP_HP); a.cal("SDREST")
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
        o = 1 - e; tabs.append("GUT%d" % e); a.label(tabs[-1])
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
    # 768 +- the result, in bank-1 $40:$41 (aligned with $00:$01: one array move each way); uses $40, $41
    sk = L("px")
    a.movrr(0x40, 0x00); a.movrr(0x41, 0x01)
    a.an(0x5F, 0xFF); a.jmp(sk, cc="NZ", neg=True); a.cmpm(0x40, 0x41)   # (negative: 0 - it)
    a.label(sk); a.sb(0x41, 0x100 - 3)                     # + 768 ($0300)
    a.movrr0(0x00, 0x40); a.movrr0(0x01, 0x41); a.rtn()


def emit_proj_y(a):
    """PROJY: bank-0 $00,$01 = E - 16*h (signed), bank-1 $42,$43 = LFOC - lz.
    Result: bank-0 $00,$01 = 128 + FOC*(E-16h)/z / 4.
    Byte-scale Y: 0-255 for 64 rows at 4 subpixels each, center 128."""
    a.label("PROJY")
    a.cal("LOGPOS")
    a.addm0(0x02, 0x42, 2)
    a.label("PROJYE")                                      # (from a cached log: $02,$03 = log total, $5F = sign)
    a.cal("EXP")
    # (EXP's result >> 2), negated if negative, + 128, in bank-1 $40:$41 (aligned with $00:$01); uses $40, $41
    sk, nc = L("py"), L("pyc")
    a.movrr(0x40, 0x00); a.movrr(0x41, 0x01); a.shr16(0x40, 0x41, 2)
    a.an(0x5F, 0xFF); a.jmp(sk, cc="NZ", neg=True); a.cmpm(0x40, 0x41)
    a.label(sk); a.sb(0x40, 0x80); a.jmp(nc, cc="C"); a.sb(0x41, 0xFF); a.label(nc)   # + 128
    a.movrr0(0x00, 0x40); a.movrr0(0x01, 0x41); a.rtn()


N.QSQ = 0x5600       # quarter squares in RAM (4 pages): q(n) = n n / 4 at QSQ + 2 n (lo, hi), n < 512


def emit_qsq_init(a):
    """At start: the quarter squares into RAM, interleaved (native.py's, which keeps lo and hi bytes in separate
    pages: the Doom renderer's): q(n + 1) = q(n) + d, d growing by 1 after each odd n."""
    a.ld(0x50, 0); a.ld(0x51, 0); a.ld0(0x10, 0); a.ld0(0x11, 0); a.ld(0x58, 1); a.ld(0x59, 0)   # q, d, 1
    a.ld0(0x14, 0); a.ld(0x5D, 2); a.ldw(2, N.QSQ - 1)
    a.label("qs_l"); a.st_inc(0x50, 2); a.st_inc(0x51, 2)
    a.movrr(0x57, 0x14); a.an(0x57, 1); a.jmp("qs_e", cc="NZ", neg=True); a.addm0(0x10, 0x58, 2)
    a.label("qs_e"); a.addm(0x50, 0x10, 2); a.ad(0x14, 1)
    a.movrr(0x57, 0x14); a.an(0x57, 0xFF); a.jmp("qs_l", cc="NZ"); a.sb(0x5D, 1); a.jmp("qs_l", cc="NZ")


def emit_mul(a):
    """MUL: bank-1 acc $50..$52 = -(p * k), p = T1 (unsigned 16-bit), k = KP (signed byte, |k| <= 64): two 8 x 8
    products by quarter squares, a m = q(a + m) - q(|a - m|) (the high byte's skipped when it is 0), each q one
    2-byte LDM at QSQ + 2 n (native.py's MUL, with its tables interleaved)."""
    QB = N.QSQ >> 8
    a.label("MUL")
    a.ld(0x5D, 0); mov8(a, KP + 1, KP)
    p = L("mk")
    test8(a, KP, 0x80); a.jmp(p, cc="NZ", neg=True); a.ld(0x5D, 1); neg8(a, KP + 1, KP)
    a.label(p); a.movrr(0x5C, KP + 1)
    def qs(src, sq, s_b1, dq, d_b1):                           # q(a + m) -> sq, sq + 1; q(|a - m|) -> dq, dq + 1
        a.movrr(0x48, src); a.byu(0x49); a.addm(0x48, 0x00, 2)  # a + m (m: bank 0 $00, $01 = 0; no carry out)
        a.roum(0x48, 0x49); a.sb(0x49, 0x100 - QB)              # QSQ + 2 (a + m)
        a.movrr0(0x38, 0x48); b1(a, 0x78, 0x49); a.ldm(sq, sq + 1, ireg=0, bank1=s_b1)
        ab = L("qa"); a.movrr(0x5E, src); a.subrr(0x5E, 0x00); a.jmp(ab, cc="C", neg=True); a.cmp(0x5E)
        a.label(ab)
        a.byu(0x5F); a.biu(0x5E); a.rou(0x5F); a.sb(0x5F, 0x100 - QB)   # QSQ + 2 |a - m|
        a.movrr0(0x38, 0x5E); b1(a, 0x78, 0x5F); a.ldm(dq, dq + 1, ireg=0, bank1=d_b1)
    a.movrr0(0x00, 0x5C); a.ld0(0x01, 0)
    qs(T1, 0x50, True, 0x00, False)                            # p lo * m -> $50, $51
    a.subm(0x50, 0x00, 2); a.ld(0x52, 0)
    z = L("mz"); a.movrr(0x5E, T1 + 1); a.an(0x5E, 0xFF); a.jmp(z, cc="NZ", neg=True)
    a.movrr0(0x00, 0x5C); a.ld0(0x01, 0)
    qs(T1 + 1, 0x01, False, 0x49, True)                        # p hi * m -> bank 0 $01, $02
    a.subm0(0x01, 0x49, 2); a.ld0(0x00, 0); a.addm(0x50, 0x00, 3)
    a.label(z)
    q = L("mn"); a.an(0x5D, 0xFF); a.jmp(q, cc="NZ")          # k < 0: -(p k) = +p |k|
    for r in range(3): a.movrr0(r, 0x50 + r)
    a.ld(0x50, 0); a.ld(0x51, 0); a.ld(0x52, 0); a.subm(0x50, 0x00, 3)
    a.label(q); a.rtn()
RAMBUF = 0x7000      # scratch output for tests


def rom_tables(labels):
    # LOGM, EXPM from N.tables() (skip N.SINT — we have our own 1024-byte SIN table)
    blobs = [(a, b) for a, b in N.tables() if a != N.SINT]
    blobs += (log_tables_fold(labels) if LOGFOLD else N.log_tables(labels)) + [N.log8_table(L8F)] + N.exp_tables(labels)
    return blobs


LOGFOLD = os.environ.get("LOGFOLD", "1") == "1"
TRUNC16 = os.environ.get("TRUNC16") == "1"       # measurement: XTERM / YTERM products truncated to 16 bits


def emit_log_fold(a):
    """LOG as N.emit_log(l8=L8F), but the high byte picks its ending straight away (LJLO[0]: the low byte's path),
    with no tests, and each ending sets its own integer part (16 - its shifts): no LLZ lookup on that path."""
    a.label("LOG")
    a.ld0(0x38, 0); a.ld(0x78, N.LJLO >> 8); a.ld_ro(0x5B, 0x01)
    a.movrr(0x59, 0x01); a.movrr(0x58, 0x00)
    a.movrr0(0x1E, 0x5B); pg = len(a.buf); a.ld(0x5C, 0); a.ijmp(0x1E, 0x5C)
    a.label("lgf_lo")                                                   # high byte 0 (LLZ[0] = 8, L8F[0] = 0: 0 -> 0)
    a.ld(0x78, N.LLZ >> 8); a.ld_ro(0x5A, 0x00); a.sb(0x5A, 8)          # int = 7 - lz
    a.ld(0x78, L8F >> 8); a.ld_ro(0x5B, 0x00)                           # frac
    a.movrr0(0x02, 0x5B); a.movrr0(0x03, 0x5A); a.rtn()
    t = Asm(0); t.label("lgf_lo"); _log_ends_fold(t); t.assemble(); N.in_page(a, t.labels["lgf_s7"] + 1)
    a.label("lgf_run"); a.buf[pg + 2] = a.labels["lgf_run"] >> 8
    _log_ends_fold(a)


def _log_ends_fold(a):
    a.label("lgf_z"); a.jmp("lgf_lo")
    for n in range(8, 0, -1):                                           # n = lz + 1 shifts of $59:$58
        a.label(f"lgf_s{8 - n}")
        if n == 8: a.movrr0(0x38, 0x58)
        else:
            k = n
            if k >= 4: a.dium(0x58, 0x59); k -= 4
            for _ in range(k): a.biu(0x58); a.rou(0x59)
            a.movrr0(0x38, 0x59)
        a.ld(0x78, N.LOGM >> 8); a.ldm(0x02, 0x02, ireg=0, bank1=False); a.ld0(0x03, 16 - n); a.rtn()


def log_tables_fold(labels):
    lz = [7 - b.bit_length() + 1 if b else 0 for b in range(256)]
    adr = [labels["lgf_z"]] + [labels[f"lgf_s{7 - lz[b]}"] for b in range(1, 256)]
    assert len({x >> 8 for x in adr}) == 1
    return [(N.LJLO, bytes(x & 0xFF for x in adr)), (N.LLZ, bytes([8] + [(15 - lz[b]) & 0xFF for b in range(1, 256)]))]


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


def emit_frame_start(a):
    """Clear bitmap and set up arena window."""
    a.label("FSTART")
    # Clear bitmap: 8 bands × 96 bytes = 768 bytes of zeros
    a.ldm_fill(0x48, 0x4F, 0)
    for b in range(8):
        a.ldw(2, ((BM + b) << 8) - 1); a.cal("ST96")
    # The root window: the whole screen, its lines flat at 0 and 4 H (one block of one span: 3 + WSPAN bytes); no walls yet
    a.ldw(2, ARENA - 1)
    a.ld(0x48, 1); a.ld(0x49, 0); a.ld(0x4A, 0); a.ld(0x4B, 0); a.ld(0x4C, FI.W - 1); a.stm(0x48, 0x4C, ireg=2, bank1=True)
    for v in (0, 4 * FI.H):
        a.ld(0x48, 0); a.ld(0x49, v & 0xFF); a.ld(0x4A, v >> 8); a.ld(0x4B, 0); a.ld(0x4C, 0); a.ld(0x4D, 2)
        a.ld(0x4E, FI.W - 1); a.ld(0x4F, v & 0xFF); a.ld(0x50, v >> 8)
        a.stm(0x48, 0x4F, ireg=2, bank1=True); a.stm(0x50, 0x50, ireg=2, bank1=True)
    a.ld(0x48, 0); a.stm(0x48, 0x48, ireg=2, bank1=True)                           # depth 0
    a.ldm_fill(0x48, 0x4F, 0); a.invm(0x48, 0x4F)                                   # no walls drawn yet ($FF: the
                                                                                     # fill's immediate is 6 bits)
    for t in (WE_R, WS_R):
        a.ldw(2, t - 1)
        for _ in range(13): a.stm(0x48, 0x4F, ireg=2, bank1=True)
    # CW = the root window, depth 0; AWPT just past it
    a.ld(0x40, ARENA & 0xFF); a.ld(0x41, ARENA >> 8); st_ptr(a, 0x40, CW)
    awpt_init = ARENA + 3 + WSPAN
    a.ld(0x40, awpt_init & 0xFF); a.ld(0x41, awpt_init >> 8); st_ptr(a, 0x40, AWPT)
    a.rtn()
    a.label("ST96")                                         # 96 bytes of $48..$4F from IZ + 1
    for _ in range(12): a.stm(0x48, 0x4F, ireg=2, bank1=True)
    a.rtn()


def emit_finish(a):
    """The fill along the rows, straight to the LCD (as zonewalknative.py's): per band, a byte (8 rows of a column)
    is the last column's XOR its toggles, 8 columns at a time in registers."""
    import drawkernel as DK
    a.label("FINISH")
    for b in range(8):
        if b % 4 == 0: DK.gfx_cmd(a, b // 4)
        a.ldw(1, (BM + b) << 8); a.ld(0x47, 12); a.ld0(0x1D, 0x00)
        g = L("lc"); a.label(g)
        a.ldm(0x48, 0x4F, ireg=1, bank1=True); a.xorrr(0x48, 0x1D)
        for k in range(1, 8): a.movrr0(0x1D, 0x47 + k); a.xorrr(0x48 + k, 0x1D)
        a.movrr0(0x1D, 0x4F); a.stlem(0x48, 0x4F, DAT)
        a.sb(0x47, 1); a.jmp(g, cc="NZ")
    a.rtn()


def emit_corner_geo(a):
    """WCORN (PIECE's tail, a wall's piece: PCA, PCB, RUNV, REC[0]'s rows): a corner line where it meets a wall piece drawn
    already (another run) at either end: two toggle runs (RTR) over the rows both cover; then it among the pieces
    drawn (WE, WS). (freezoneedge.py's.)"""
    def at(c, t):                                              # I0 = table t's byte for column c (bank-1)
        a.movrr0(0x38, c); a.ad(0x38, t & 0xFF); a.ld(0x78, t >> 8)
    def get(c, t, r): at(c, t); a.ld_io(0x1C, 0, 0); a.movrr(r, 0x1C)
    def put(c, t, r): at(c, t); a.movrr0(0x1C, r); a.st_io(0x1C, 0, 0)
    a.label("WCORN")
    ld8(a, 0x40, PCA); ld8(a, 0x41, PCB); ld8(a, 0x42, RUNV)
    a.ldw(0, REC[0] + 6); a.ldm(0x44, 0x45, ireg=0, bank1=True); a.ldw(0, REC[0] + 14); a.ldm(0x46, 0x47, ireg=0, bank1=True)
    reg = L("wcr")                                             # $42: its run ($FF: none); its top's rows $44, $45 (at PCA,
                                                               # PCB), its bottom's $46, $47
    b1(a, 0x56, 0x42); a.xr(0x56, 0xFF); a.jmp(reg, cc="NZ", neg=True)
    for side in ("left", "right"):
        nx = L("wcn")
        if side == "left":                                     # a piece ending at PCA - 1: a line at PCA
            b1(a, 0x48, 0x40); a.an(0x48, 0xFF); a.jmp(nx, cc="NZ", neg=True); a.sb(0x48, 1)
            tr, tt, tb, k, mine = WE_R, WE_T, WE_B, 0x40, (0x44, 0x46)
        else:                                                  # one starting at PCB + 1: a line at PCB + 1
            b1(a, 0x48, 0x41); a.sb(0x48, 0xFF)
            tr, tt, tb, k, mine = WS_R, WS_T, WS_B, 0x48, (0x45, 0x47)
        get(0x48, tr, 0x49); b1(a, 0x56, 0x49); a.xr(0x56, 0xFF); a.jmp(nx, cc="NZ", neg=True)   # none
        b1(a, 0x56, 0x49); a.movrr0(0x1C, 0x42); a.subrr(0x56, 0x1C); a.jmp(nx, cc="NZ", neg=True)   # the same run
        get(0x48, tt, 0x5A); get(0x48, tb, 0x5B)               # its rows there; the rows both cover
        _umax(a, 0x5A, mine[0]); _umin(a, 0x5B, mine[1])
        b1(a, 0x56, 0x5B); a.movrr0(0x1C, 0x5A); a.subrr(0x56, 0x1C); a.jmp(nx, cc="C"); a.jmp(nx, cc="NZ", neg=True)
        a.ldw(0, WCS - 1); a.stm(0x40, 0x47, ireg=0, bank1=True)                     # (kept over RTR)
        b1(a, 0x74, k); b1(a, 0x4C, 0x5A); b1(a, 0x4D, 0x5B); a.cal("RTR")           # column k
        b1(a, 0x5A, 0x4C); b1(a, 0x5B, 0x4D); a.ldw(0, WCS); a.ldm(0x40, 0x47, ireg=0, bank1=True)
        b1(a, 0x74, k); a.sb(0x74, 0xFF); a.cal("RTR")         # and back at k + 1
        a.ldw(0, WCS); a.ldm(0x40, 0x47, ireg=0, bank1=True)
        a.label(nx)
    a.label(reg)                                               # it, among the pieces drawn: ending at PCB, from PCA
    put(0x41, WE_R, 0x42); put(0x41, WE_T, 0x45); put(0x41, WE_B, 0x47)
    put(0x40, WS_R, 0x42); put(0x40, WS_T, 0x44); put(0x40, WS_B, 0x46)
    a.rtn()


def emit_corner(a):
    """FLIP: the pixel of y (bank-1 $50: TPG's byte y) in column $4D (two BT toggles: the bitmap holds differences)."""
    a.label("FLIP")
    a.movrr0(0x06, 0x50); a.ldw(0, TPG); a.ld_ro(0x58, 0x06, ireg=0)
    ok = L("fo"); b1(a, 0x56, 0x58); a.sb(0x56, 64); a.jmp(ok, cc="C"); a.ld(0x58, 63); a.label(ok)
    b1(a, 0x74, 0x4D); a.cal("BT"); a.sb(0x74, 0xFF); a.cal("BT")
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


# ================================================================ edges
# Nothing per column. A line is a descriptor (LDESC bytes): a column c_a and its value there v_a (quarter
# pixels, at the column's centre), log2 of its slope per column Ls (8.8, as LOG gives), flags (bit 0: falling,
# bit 1: flat), a second column c_b and its value v_b: at a column c >= c_a its value is v_a +- EXP(Ls +
# LOGK[c - c_a]) (at c_a, c_b: no work). A window's lines are anchored at its spans' ends. A window is n, then n
# spans of WSPAN bytes: lo, hi (columns), the top line's descriptor, the bottom line's.
# A side, within each window span (a stretch: its columns within the span's), is cut only where two of its
# lines cross: where, from their values at the stretch's two ends (one LOG/EXP divide). Each piece is decided
# at its first column; a face over it is a run of rows there, a run past its last column, and its two lines
# between as edges (EDGE2: a toggle per row crossed, the rows that share a column toggled together). A wall's
# pieces' corner lines are drawn as they are (WCORN).
LDESC, WSPAN = 9, 21                    # (a span: lo, hi, the top line's descriptor, the bottom's, its depth)
OWN = 0x40D0                            # 4 descriptors: the side's yf, yc, ybf, ybc (to $40F4)
SRCP = 0x4020                           # 7 × 2: the stretch's lines (descriptor addresses): T, B, yf, yc, ybf, ybc
VA, VB, PV = 0x4030, 0x4040, 0x4050     # 7 × 2: the lines' values at the stretch's first, last column, the piece's first
REC = (0x4148, 0x4158, 0x4168)          # per face (child / wall, lintel, step) its record, as EDGE2 reads its edges: the top's
                                        # (a, b, va (2), vb (2), ra, rb), then the bottom's (PIECE0 writes, FACE2, WCORN, CHADD read)
DA = 0x4142                             # 3 bytes: per face (child / wall, lintel, step) its code: bit 0 the top its
                                        # second line, 1 the bottom its second, 2 drawn (PIECE)
SFLG = 0x409D                           # drawn (open)
WSP, WST, WSMAX = 0x409E, 0x4102, 32    # the work stack: count; (first, last column) each (WST - 1 in its page)
SLO, SHI, PCA, PCB = 0x4070, 0x4071, 0x4072, 0x4073
SPCUR, SPCNT, SMODE, NLN = 0x4074, 0x4076, 0x4077, 0x4078   # next window span, spans left, mode, lines (4, 6)
LDX, LT, TZ, OCNT = 0x40C0, 0x40C2, 0x40C6, 0x40C7     # OWNL: log dX, log t (at k_lo, k_hi), t = 0, the count
RUNV = 0x4082                           # 2 bytes: the wall's run
CHW = 0x4094                            # 2 bytes: the child window (MKWIN2)
SPNX = 0x409C                           # the next piece's first column
PW, PS = 0x4060, 0x40B0                 # 7 × 2: the lines' values at the piece's last column (PV + 16: VALS2's STM
                                        # with an offset); their mean (half each)
CHN, CHS = 0x530F, 0x5310               # the child's spans: count, then lo, hi, top, bottom descriptor addresses, the
CHMAX, CHE = 11, 15                     # top's values at lo, hi, the bottom's, the depth (CHE bytes each; one page)
# Corner lines, as the walls are drawn (freezoneedge.py): a wall's piece meeting another wall's (a different run)
# at one of its ends, a line in that column over the rows both cover: two toggle runs (RTR), at k and k + 1. Per
# column the piece ending there (WE: run, its rows there) and the one starting there (WS); the latest only.
WE_R, WE_T, WE_B = 0x5000, 0x5068, 0x5100     # per column 0 .. 96 (run $FF: none)
WS_R, WS_T, WS_B = 0x5180, 0x5200, 0x5270
WCS = 0x52E0                                  # (WCORN: its registers kept over RTR, 8 bytes)
TEPS = 2                                # PIECE: lines this close at a piece's end (quarter pixels) tie there
LOGK = 0x0200                           # ROM: 96 × 2: log2 k (8.8, LOG's)
L8F = 0x1500                            # ROM: LOG's fractions for values under 256 (one page)
CRT = 0x02C0                            # ROM: 8 × 3 bytes: per crease bit (CB_*), its line (slot), and the height
                                        # (SP_HTS index) whose sign must be the given one (else $FF: none)
assert CHS + CHE * CHMAX <= XT and (CHS & 0xFF) >= CHE + 1 and (CHS & 0xFF) + CHE * CHMAX <= 0x100 and PS + 14 <= LDX and OWN + 4 * LDESC <= 0x4100 and all(t & 0xFF <= 0xFF - 96 for t in (WE_R, WE_T, WE_B, WS_R, WS_T, WS_B)) and WE_T >= WE_R + 104 and WS_T >= WS_R + 104 and WS_B + 97 <= WCS and WCS + 8 <= CHN


def edge_tables():
    out = [(LOGK, b"".join(log88(k).to_bytes(2, "little") for k in range(96)))]
    out.append((CRT, bytes(sum(([slot] + (list(need) if need else [0xFF, 0]) for slot, need in CRTAB), []))))
    return out


def _ldv(a, arr, idx_b1, dst_b0):
    """Bank-0 dst:dst+1 = arr[idx] (2-byte entries; idx bank-1, under 128). Uses I0, $56, $66, $67, b0 $06."""
    b1(a, 0x56, idx_b1); a.biu(0x56); a.movrr0(0x06, 0x56)
    a.ldw(0, arr); a.ldm_ro(0x66, 0x06, 2, ireg=0); a.movrr0(dst_b0, 0x66); a.movrr0(dst_b0 + 1, 0x67)


def _logk(a, k_b1):
    """Bank-1 $62:$63 = LOGK[k] (k bank-1, under 128; $56 ends 2 k). Uses I0, $56, b0 $1A."""
    if k_b1 != 0x56: b1(a, 0x56, k_b1)
    a.biu(0x56); a.movrr0(0x1A, 0x56)
    a.ldw(0, LOGK); a.ldm_ro(0x62, 0x1A, 2, ireg=0)


def _st16(a, src_b0, adr):
    """RAM adr (2 bytes) = bank-0 src:src+1."""
    a.ldw(0, adr - 1); a.stm(src_b0, src_b0 + 1, ireg=0, bank1=False)


def _ld16(a, dst_b0, adr):
    a.ldw(0, adr); a.ldm(dst_b0, dst_b0 + 1, ireg=0, bank1=False)


def emit_edges(a, b, c, d):
    """The routines, in code segments a, b, c."""
    # --- SCMP: carry = b0 $20:$21 < $22:$23 (signed). Uses $56, $57, $1C.
    a.label("SCMP")
    dn = L("scd")
    a.movrr(0x56, 0x21); a.xr(0x56, 0x80); a.movrr(0x57, 0x23); a.xr(0x57, 0x80)
    a.movrr0(0x1C, 0x57); a.subrr(0x56, 0x1C); a.jmp(dn, cc="NZ")
    a.movrr(0x56, 0x20); a.subrr(0x56, 0x22)
    a.label(dn); a.rtn()
    # --- ADIF: bank-1 $50:$51 = |$20:$21 - $22:$23| (b0; unsigned); $5D = 1 if $20:$21 < $22:$23
    a.label("ADIF")
    a.cal("SCMP"); ng = L("adn"); a.jmp(ng, cc="C")
    a.ld(0x5D, 0); a.movrr(0x52, 0x20); a.movrr(0x53, 0x21); a.subm(0x52, 0x22, 2); b1(a, 0x50, 0x52); b1(a, 0x51, 0x53); a.rtn()
    a.label(ng)
    a.ld(0x5D, 1); a.movrr(0x50, 0x22); a.movrr(0x51, 0x23); a.subm(0x50, 0x20, 2); a.rtn()
    # --- EVALX: bank-1 $48:$49 = the line (descriptor in bank-1 $47, $48..$4F: c_a, v_a, Ls, flags, c_b, v_b) at
    #     column c_a + bank-1 $56 (not c_a, not c_b, the line not flat): v_a +- EXP(Ls + log2 k). (v_a and the
    #     result share $48:$49, EXP's $00:$01 aligned with them; Ls at $4A:$4B, aligned with EXP's $02:$03.)
    #     Uses I0, $00..$03, $06, $07, $48, $49, $56..$5C, $5E, $62, $63, $1C..$1E.
    a.label("EVALX")
    sub = L("evs")
    _logk(a, 0x56)
    a.movrr0(0x02, 0x4A); a.movrr0(0x03, 0x4B); a.addm0(0x02, 0x62, 2)
    a.cal("EXP")
    a.bit_i(0x4C, 1); a.jmp(sub, cc="NZ", neg=True)            # (BIT: Z if set) falling: subtract
    a.addm(0x48, 0x00, 2); a.rtn()
    a.label(sub); a.subm(0x48, 0x00, 2); a.rtn()
    # --- EVALX0: EVALX's value in bank-0 $00:$01 instead, v_a ($48:$49) kept
    a.label("EVALX0")
    sub = L("evt")
    _logk(a, 0x56)
    a.movrr0(0x02, 0x4A); a.movrr0(0x03, 0x4B); a.addm0(0x02, 0x62, 2)
    a.cal("EXP")
    a.bit_i(0x4C, 1); a.jmp(sub, cc="NZ", neg=True)
    a.addm0(0x00, 0x48, 2); a.rtn()
    a.label(sub); a.subm0(0x00, 0x48, 2); a.cmpm(0x00, 0x01); a.rtn()   # v_a - e = -(e - v_a)
    # --- VALS: the stretch's first NLN lines (SRCP, walked by I1) at column bank-1 $65 → the array at page $40, low
    #     byte bank-1 $64 (stored through I2, from bank 1). Each line's descriptor loaded once: flat, at c_b, at c_a:
    #     its value; else EVALX. LOG / EXP leave I1, I2 alone.
    a.label("VALS")
    a.ldw(1, SRCP)
    b1(a, 0x56, 0x64); a.sb(0x56, 1); a.ld(0x57, PV >> 8); set_ireg(a, 2, 0x56, 0x57)
    for k in range(6):
        if k == 4: ld8(a, 0x56, NLN); a.xr(0x56, 4); a.jmp("RT_x", cc="NZ", neg=True)
        st, nb, sb_ = L("vls"), L("vlb"), L("vlv")
        a.ldm(0x38, 0x38, ireg=1, bank1=False); a.ldm(0x78, 0x78, ireg=1, bank1=True)   # I0 = the descriptor
        a.ldm(0x47, 0x47, ireg=0, bank1=True); a.ldm(0x48, 0x4F, ireg=0, bank1=True)   # c_a; v_a, Ls, flags, c_b, v_b
        b1(a, 0x56, 0x4C); a.an(0x56, 2); a.jmp(st, cc="NZ")             # flat: v_a
        b1(a, 0x56, 0x65); a.movrr0(0x1C, 0x4D); a.subrr(0x56, 0x1C); a.jmp(nb, cc="NZ")
        b1(a, 0x56, 0x65); a.movrr0(0x1C, 0x47); a.subrr(0x56, 0x1C); a.jmp(st, cc="NZ", neg=True)   # at c_a (first)
        a.stm(0x4E, 0x4F, ireg=2, bank1=True); a.jmp(sb_)              # at c_b: v_b
        a.label(nb)
        b1(a, 0x56, 0x65); a.movrr0(0x1C, 0x47); a.subrr(0x56, 0x1C); a.jmp(st, cc="NZ", neg=True)   # at c_a
        a.cal("EVALX")
        a.label(st); a.stm(0x48, 0x49, ireg=2, bank1=True)
        a.label(sb_)
    a.rtn()
    # --- VALS2: VALS at two columns at once, each descriptor loaded once: bank-1 $65 → PV, $66 → PW (the second
    #     value from bank 0, by STM at I2 + PW - PV + 1). Uses VALS's, EVALX's, $67.
    a.label("VALS2")
    a.ldw(1, SRCP); a.ldw(2, PV - 1); ld8(a, 0x67, NLN)
    lp = L("v2l"); a.label(lp)
    fl, nbb, evb, bd, nba, sta, nx = L("v2f"), L("v2b"), L("v2e"), L("v2d"), L("v2a"), L("v2s"), L("v2n")
    a.ldm(0x38, 0x38, ireg=1, bank1=False); a.ldm(0x78, 0x78, ireg=1, bank1=True)   # I0 = the descriptor
    a.ldm(0x47, 0x47, ireg=0, bank1=True); a.ldm(0x48, 0x4F, ireg=0, bank1=True)   # c_a; v_a, Ls, flags, c_b, v_b
    b1(a, 0x56, 0x4C); a.an(0x56, 2); a.jmp(fl, cc="NZ")                 # flat: v_a at both
    # (as VALS: at c_a, v_a, before at c_b, v_b: they differ where c_a = c_b)
    va_ = L("v2v")
    b1(a, 0x56, 0x66); a.movrr0(0x1C, 0x4D); a.subrr(0x56, 0x1C); a.jmp(nbb, cc="NZ")   # the second column (mostly c_b)
    b1(a, 0x56, 0x66); a.movrr0(0x1C, 0x47); a.subrr(0x56, 0x1C); a.jmp(va_, cc="NZ", neg=True)
    a.movrr0(0x00, 0x4E); a.movrr0(0x01, 0x4F); a.jmp(bd)                # at c_b (not c_a): v_b
    a.label(nbb)
    b1(a, 0x56, 0x66); a.movrr0(0x1C, 0x47); a.subrr(0x56, 0x1C); a.jmp(evb, cc="NZ")
    a.label(va_); a.movrr0(0x00, 0x48); a.movrr0(0x01, 0x49); a.jmp(bd)  # at c_a: v_a
    a.label(evb); a.cal("EVALX0")                                        # ($56: k)
    a.label(bd); a.stm_io(0x00, 0x01, 2, PW - PV + 1)
    b1(a, 0x56, 0x65); a.movrr0(0x1C, 0x47); a.subrr(0x56, 0x1C); a.jmp(sta, cc="NZ", neg=True)   # the first: at c_a
    b1(a, 0x57, 0x65); a.movrr0(0x1C, 0x4D); a.subrr(0x57, 0x1C); a.jmp(nba, cc="NZ")
    a.stm(0x4E, 0x4F, ireg=2, bank1=True); a.jmp(nx)                     # at c_b: v_b
    a.label(nba)
    a.cal("EVALX")
    a.label(sta); a.stm(0x48, 0x49, ireg=2, bank1=True); a.jmp(nx)
    a.label(fl); a.movrr0(0x00, 0x48); a.movrr0(0x01, 0x49)
    a.stm_io(0x00, 0x01, 2, PW - PV + 1); a.stm(0x48, 0x49, ireg=2, bank1=True)
    a.label(nx); a.sb(0x67, 1); a.jmp(lp, cc="NZ")
    a.rtn()

    # --- OWNL: the side's first bank-1 $64 lines (SP_X0, SP_X1, SP_Y0, SP_Y1, from SP_KC's k_lo) → OWN
    a0, a = a, d
    a.label("OWNL")
    ld8(a, 0x56, SP_FF); a.an(0x56, F_SLOPE); a.jmp("DEPTH", cc="NZ", neg=True)   # every line level: DEPTH
    st8(a, 0x64, OCNT)
    a.ldw(0, SP_X0); a.ldm(0x20, 0x23, ireg=0, bank1=False)    # X0, X1
    a.movrr(0x50, 0x22); a.movrr(0x51, 0x23); a.subm(0x50, 0x20, 2)
    a.movrr0(0x00, 0x50); a.movrr0(0x01, 0x51); a.cal("LOG"); a.movrr(0x42, 0x02); a.movrr(0x43, 0x03)   # log dX
    ld_ptr(a, 0x40, SP_KC)                                     # k_lo, k_hi (kept: $40, $41)
    for k, lt in ((0, 0x62), (1, 0x4A)):                       # t = 16 k + 8 - X0 at k_lo, k_hi: log t ($62, $4A)
        b1(a, 0x56, 0x40 + k); a.ld(0x57, 0); a.shl16(0x56, 0x57, 4)
        sk = L("owk"); a.sb(0x56, 0xF8); a.jmp(sk, cc="C"); a.sb(0x57, 0xFF); a.label(sk)
        b1(a, 0x50, 0x56); b1(a, 0x51, 0x57); a.subm(0x50, 0x20, 2)
        if k == 0:
            tz = L("owz"); a.ld(0x66, 1); b1(a, 0x57, 0x50); a.movrr0(0x1C, 0x51); a.orrr(0x57, 0x1C); a.jmp(tz, cc="NZ", neg=True)
            a.ld(0x66, 0)                                      # $66: t = 0 at k_lo
        a.movrr0(0x00, 0x50); a.movrr0(0x01, 0x51); a.cal("LOG"); a.movrr(lt, 0x02); a.movrr(lt + 1, 0x03)
        if k == 0: a.label(tz)
    for i in range(4):
        if i == 2: ld8(a, 0x56, OCNT); a.sb(0x56, 2); a.jmp("RT_x", cc="NZ", neg=True)
        flat, store = L("owf"), L("ows")
        a.ldw(0, SP_Y0 + 2 * i); a.ldm(0x20, 0x21, ireg=0, bank1=False)
        a.ldw(0, SP_Y1 + 2 * i); a.ldm(0x22, 0x23, ireg=0, bank1=False)
        b1(a, 0x68, 0x40); b1(a, 0x44, 0x41)                   # c_a = k_lo, c_b = k_hi
        a.movrr(0x69, 0x20); a.movrr(0x6A, 0x21); a.movrr(0x45, 0x20); a.movrr(0x46, 0x21)   # v_a = v_b = Y0
        a.cal("ADIF")                                          # |dY|; $5D: rising
        b1(a, 0x56, 0x50); a.movrr0(0x1C, 0x51); a.orrr(0x56, 0x1C); a.jmp(flat, cc="NZ", neg=True)
        a.ld(0x6D, 1); a.movrr0(0x1C, 0x5D); a.subrr(0x6D, 0x1C)              # falling = 1 - rising
        a.movrr0(0x00, 0x50); a.movrr0(0x01, 0x51); a.cal("LOG"); a.movrr(0x4C, 0x02); a.movrr(0x4D, 0x03)   # log |dY|
        a.ad(0x03, 4); a.subm0(0x02, 0x42, 2); a.movrr(0x6B, 0x02); a.movrr(0x6C, 0x03)   # Ls = log|dY| + log 16 - log dX
        for lt, v, skip in ((0x62, 0x69, True), (0x4A, 0x45, False)):     # v = Y0 +- |dY| t / dX
            nx = L("own")
            if skip: a.an(0x66, 0xFF); a.jmp(nx, cc="NZ")
            a.movrr0(0x02, 0x4C); a.movrr0(0x03, 0x4D); a.addm0(0x02, lt, 2); a.subm0(0x02, 0x42, 2)
            a.cal("EXP")
            a.movrr(0x48, 0x20); a.movrr(0x49, 0x21)
            ad_ = L("owa"); a.bit_i(0x6D, 1); a.jmp(ad_, cc="NZ")
            a.subm(0x48, 0x00, 2); a.jmp(ad_ + "x")
            a.label(ad_); a.addm(0x48, 0x00, 2)
            a.label(ad_ + "x"); b1(a, v, 0x48); b1(a, v + 1, 0x49)
            a.label(nx)
        a.jmp(store)
        a.label(flat); a.ld(0x6B, 0); a.ld(0x6C, 0); a.ld(0x6D, 2)
        a.label(store)
        a.ldw(0, OWN + LDESC * i - 1); a.stm(0x68, 0x6D, ireg=0, bank1=True); a.stm(0x44, 0x46, ireg=0, bank1=True)
    a.rtn()
    # --- TIE: lines $4C, $4D within TEPS (quarter pixels) of each other at PCA ($5F = 1) or else at PCB ($5F = 0):
    #     carry set; neither: clear. Uses I0, $50..$53, $56, $57, $5D, $1C, b0 $06, $07, $20..$23.
    a.label("TIE")
    for arr, r in ((PV, 1), (PW, 0)):
        no = L("tin")
        _ldv(a, arr, 0x4C, 0x20); _ldv(a, arr, 0x4D, 0x22); a.cal("ADIF")
        b1(a, 0x56, 0x51); a.an(0x56, 0xFF); a.jmp(no, cc="NZ")
        b1(a, 0x56, 0x50); a.sb(0x56, TEPS + 1); a.jmp(no, cc="C", neg=True)
        a.ld(0x5F, r); a.stc(scratch=0x57); a.rtn()                # (stc's scratch: not $5F)
        a.label(no)
    a.clc(); a.rtn()
    a = a0

    # --- CROSS2: lines $4C, $4D, whose order differs between PCA and PCB (PV, PW): bank-1 $5E = the column
    #     after their crossing, PCA + |d0| (PCB - PCA) / (|d0| + |d1|) + 1, within PCA + 1 .. PCB
    a.label("CROSS2")
    _ldv(a, PV, 0x4C, 0x20); _ldv(a, PV, 0x4D, 0x22); a.cal("ADIF"); b1(a, 0x44, 0x50); b1(a, 0x45, 0x51)   # |d0|
    _ldv(a, PW, 0x4C, 0x20); _ldv(a, PW, 0x4D, 0x22); a.cal("ADIF")                                      # |d1|
    a.movrr0(0x20, 0x44); a.movrr0(0x21, 0x45); a.addm(0x50, 0x20, 2)    # sum
    ov = L("cro"); a.jmp(ov + "k", cc="C", neg=True)
    a.shr16(0x50, 0x51, 1); a.ld(0x56, 0x80); a.movrr0(0x1C, 0x56); a.orrr(0x51, 0x1C)   # (17 bits: halve both)
    a.shr16(0x44, 0x45, 1)
    a.label(ov + "k")
    a.movrr0(0x00, 0x50); a.movrr0(0x01, 0x51); a.cal("LOG"); a.movrr(0x52, 0x02); a.movrr(0x53, 0x03)   # log sum
    z = L("crz"); a.ld0(0x00, 0); a.ld0(0x01, 0)
    b1(a, 0x56, 0x44); a.movrr0(0x1C, 0x45); a.orrr(0x56, 0x1C); a.jmp(z, cc="NZ", neg=True)
    a.movrr0(0x00, 0x44); a.movrr0(0x01, 0x45); a.cal("LOG")
    ld8(a, 0x5E, PCB); ld8(a, 0x56, PCA); a.movrr0(0x1C, 0x56); a.subrr(0x5E, 0x1C); _logk(a, 0x5E)
    a.addm0(0x02, 0x62, 2); a.subm0(0x02, 0x52, 2); a.cal("EXP")
    a.label(z)
    big = L("crb"); a.movrr(0x56, 0x01); a.an(0x56, 0xFF); a.jmp(big, cc="NZ")   # (a quotient past a byte: PCB)
    ld8(a, 0x5E, PCA); a.addrr(0x5E, 0x00); a.jmp(big, cc="C"); a.sb(0x5E, 0xFF); a.jmp(big, cc="C", neg=True)   # k
    a.jmp(big + "k")
    a.label(big); ld8(a, 0x5E, PCB); a.rtn()
    a.label(big + "k")
    ld8(a, 0x56, PCB); a.movrr0(0x1C, 0x5E); a.subrr(0x56, 0x1C); sk = L("crk"); a.jmp(sk, cc="C", neg=True)
    ld8(a, 0x5E, PCB)                                                      # (past PCB: PCB)
    a.label(sk); a.rtn()

    # --- EREC: line bank-1 $6F's edge over PCA .. PCB → its record at I2 + 1 (I2 then past it): a, b, its values
    #     there (PV, PW), their rows ((v + 2) >> 2, within 0 .. H). Uses I0, $48..$4D, $56, $1D, b0 $1A, $24.
    a.label("EREC")
    b1(a, 0x56, 0x6F); a.biu(0x56); a.movrr0(0x1A, 0x56); a.movrr0(0x24, 0x56)
    ld8(a, 0x48, PCA); ld8(a, 0x49, PCB)
    a.ldw(0, PV); a.ldm_ro(0x4A, 0x1A, 2, ireg=0); a.ldw(0, PW); a.ldm_ro(0x4C, 0x24, 2, ireg=0)
    a.stm(0x48, 0x4D, ireg=2, bank1=True)                     # a, b, va, vb
    for lo in (0x4A, 0x4C):                                    # the rows, in place
        ng, big, dn = L("erg"), L("erb"), L("erd")
        a.adm_i(lo, lo + 1, 2)
        a.bit_i(lo + 1, 0x80); a.jmp(ng, cc="NZ", neg=True)
        a.an(lo + 1, 0xFF); a.jmp(big, cc="NZ")
        a.shr(lo, 2); a.jmp(dn)
        a.label(ng); a.ld(lo, 0); a.jmp(dn)
        a.label(big); a.ld(lo, FI.H)
        a.label(dn)
    b1(a, 0x4B, 0x4C); a.stm(0x4A, 0x4B, ireg=2, bank1=True)  # ra, rb
    a.rtn()

    # --- FACE2_k: face k's record REC[k]: runs at a and past b (the rows at each), its two lines as edges
    for k, rec in enumerate(REC):
        a.label(f"FACE2_{k}")
        a.ldw(0, rec); a.ldm(0x74, 0x74, ireg=0, bank1=True)
        a.ldw(0, rec + 6); a.ldm(0x5A, 0x5A, ireg=0, bank1=True); a.ldw(0, rec + 14); a.ldm(0x5B, 0x5B, ireg=0, bank1=True)
        a.cal("RTR")
        a.ldw(0, rec); a.cal("EDGE2"); a.ldw(0, rec + 8); a.cal("EDGE2")
        a.ldw(0, rec + 1); a.ldm(0x74, 0x74, ireg=0, bank1=True)
        a.sb(0x74, 0xFF); b1(a, 0x56, 0x74); a.sb(0x56, FI.W); a.jmp("RT_x", cc="C", neg=True)
        a.ldw(0, rec + 7); a.ldm(0x5A, 0x5A, ireg=0, bank1=True); a.ldw(0, rec + 15); a.ldm(0x5B, 0x5B, ireg=0, bank1=True)
        a.jmp("RTR")

    # --- EDGE2: the line at I0 (a, b, va, vb, their rows ra, rb) as an edge over columns a + 1 .. b: the row boundaries it crosses, each a
    #     toggle of the row before it at the first column past the crossing; rows sharing a column, one RTR
    a = b
    a.label("EDGE2")
    a.ldm(0x40, 0x47, ireg=0, bank1=True)                      # a, b, va, vb, ra, rb (EREC's)
    a.movrr0(0x1C, 0x46); b1(a, 0x56, 0x47); a.subrr(0x56, 0x1C); a.jmp("E2_x", cc="NZ", neg=True)
    fl = L("e2f"); a.jmp(fl, cc="C"); a.ld(0x54, 0); a.jmp("E2_u")
    a.label(fl); a.ld(0x54, 1)                                             # $54: rows fall
    a.label("E2_u")
    b1(a, 0x4A, 0x41); a.movrr0(0x1C, 0x40); a.subrr(0x4A, 0x1C); a.jmp("E2_x", cc="NZ", neg=True)   # dc
    a.movrr0(0x20, 0x44); a.movrr0(0x21, 0x45); a.movrr0(0x22, 0x42); a.movrr0(0x23, 0x43); a.cal("ADIF")
    b1(a, 0x4C, 0x50); b1(a, 0x4D, 0x51)                                   # |dv| (ADIF's $50:$51)
    a.movrr0(0x00, 0x4C); a.movrr0(0x01, 0x4D); a.cal("LOG"); a.movrr(0x6A, 0x02); a.movrr(0x6B, 0x03)   # log |dv|
    _logk(a, 0x4A); a.movrr0(0x02, 0x62); a.movrr0(0x03, 0x63); a.ad(0x03, 10); a.subm0(0x02, 0x6A, 2)
    a.cal("EXP"); a.movrr(0x56, 0x00); a.movrr0(0x08, 0x56); a.movrr(0x56, 0x01); a.movrr0(0x09, 0x56)   # step: 4 dc 256 / |dv|
    # the first boundary: rows rise: 4 (ra + 1) - 2; fall: 4 ra - 2
    b1(a, 0x56, 0x46); b1(a, 0x57, 0x54); a.xr(0x57, 1); a.movrr0(0x1C, 0x57); a.addrr(0x56, 0x1C)   # r1
    a.ld(0x57, 0); a.shl16(0x56, 0x57, 2); a.sb(0x56, 2); sk = L("e2b"); a.jmp(sk, cc="C", neg=True); a.sb(0x57, 1); a.label(sk)
    a.movrr0(0x20, 0x56); a.movrr0(0x21, 0x57); a.movrr0(0x22, 0x42); a.movrr0(0x23, 0x43); a.cal("ADIF")   # e0
    a.ld(0x48, 0); a.ld(0x49, 0)
    z = L("e2z"); b1(a, 0x56, 0x50); a.movrr0(0x1C, 0x51); a.orrr(0x56, 0x1C); a.jmp(z, cc="NZ", neg=True)
    a.movrr0(0x00, 0x50); a.movrr0(0x01, 0x51); a.cal("LOG")
    a.addm0(0x02, 0x62, 2); a.ad(0x03, 8); a.subm0(0x02, 0x6A, 2)                    # (LOGK[dc] still in $62:$63)
    a.cal("EXP"); a.movrr(0x48, 0x00); a.movrr(0x49, 0x01)                 # U: e0 dc 256 / |dv|
    a.label(z)
    # count |rb - ra|; R: rise: ra, fall: ra - 1
    b1(a, 0x4B, 0x47); a.movrr0(0x1C, 0x46); a.subrr(0x4B, 0x1C); ab = L("e2a"); a.jmp(ab, cc="C", neg=True)
    a.ld(0x56, 0); a.movrr0(0x1C, 0x4B); a.subrr(0x56, 0x1C); b1(a, 0x4B, 0x56)
    a.label(ab)
    b1(a, 0x4C, 0x46); a.movrr0(0x1C, 0x54); a.subrr(0x4C, 0x1C)
    a.ld(0x4D, 0xFF)                                                       # the group's column: none
    lp, same, nx = L("e2l"), L("e2s"), L("e2n")
    a.label(lp)
    b1(a, 0x44, 0x49); a.an(0x48, 0xFF); sk = L("e2c"); a.jmp(sk, cc="NZ", neg=True); a.sb(0x44, 0xFF); a.label(sk)   # ceil
    sk = L("e2d"); a.an(0x44, 0xFF); a.jmp(sk, cc="NZ"); a.ld(0x44, 1); a.label(sk)
    sk = L("e2e"); a.movrr0(0x1C, 0x4A); b1(a, 0x56, 0x44); a.subrr(0x56, 0x1C); a.jmp(sk, cc="C"); b1(a, 0x44, 0x4A); a.label(sk)
    a.movrr0(0x1C, 0x40); a.addrr(0x44, 0x1C)                              # the column
    a.movrr0(0x1C, 0x44); b1(a, 0x56, 0x4D); a.subrr(0x56, 0x1C); a.jmp(same, cc="NZ", neg=True)
    a.cal("E2_f"); b1(a, 0x4D, 0x44); b1(a, 0x4E, 0x4C)
    a.label(same); b1(a, 0x4F, 0x4C)
    a.addm(0x48, 0x08, 2); sk = L("e2o"); a.jmp(sk, cc="C", neg=True); a.ld(0x48, 0xFF); a.ld(0x49, 0xFF); a.label(sk)
    rs = L("e2r"); a.an(0x54, 0xFF); a.jmp(rs, cc="NZ", neg=True); a.sb(0x4C, 1); a.jmp(nx)
    a.label(rs); a.sb(0x4C, 0xFF)
    a.label(nx); a.sb(0x4B, 1); a.jmp(lp, cc="NZ")
    a.cal("E2_f")
    a.label("E2_x"); a.rtn()
    # E2_f: toggle the group (rows $4E .. $4F, column $4D; none: $4D = $FF)
    a.label("E2_f")
    a.movrr0(0x1C, 0x4D); a.ld(0x56, 0xFF); a.subrr(0x56, 0x1C); a.jmp("RT_x", cc="NZ", neg=True)
    b1(a, 0x74, 0x4D); b1(a, 0x5A, 0x4E); b1(a, 0x5B, 0x4F)
    sk = L("e2g"); a.movrr0(0x1C, 0x5A); b1(a, 0x56, 0x5B); a.subrr(0x56, 0x1C); a.jmp(sk, cc="C")
    a.sb(0x5B, 0xFF); a.jmp("RTR")                                         # rising: [$4E, $4F + 1)
    a.label(sk); a.sb(0x5A, 0xFF); a.jmp("RTR")                            # falling: [$4F, $4E + 1)

    # --- PIECE: columns PCA .. PCB of the stretch: decided at PCA; a wall's face (and its corner lines), an
    #     opening's child span
    a = c
    a.label("PIECE")
    for at, src, dst in ((PCA, VA, PV), (PCB, VB, PW)):
        ev, go = L("pce"), L("pcg")
        ld8(a, 0x56, at); ld8(a, 0x57, SLO if at == PCA else SHI); a.movrr0(0x1C, 0x57); a.subrr(0x56, 0x1C); a.jmp(ev, cc="NZ")
        w4 = L("pc4")
        a.ldw(0, src); a.ldm(0x40, 0x47, ireg=0, bank1=True)
        a.ldw(0, dst - 1); a.stm(0x40, 0x47, ireg=0, bank1=True)
        ld8(a, 0x56, NLN); a.xr(0x56, 4); a.jmp(go, cc="NZ", neg=True)        # (4 lines: done)
        a.ldw(0, src + 8); a.ldm(0x48, 0x4B, ireg=0, bank1=True); a.ldw(0, dst + 7); a.stm(0x48, 0x4B, ireg=0, bank1=True)
        a.jmp(go)
        a.label(ev); ld8(a, 0x65, at); a.ld(0x64, dst & 0xFF); a.cal("VALS")
        a.label(go)
    a.label("PIECE0")                                          # (SPANS2's first piece: PV, PW already its ends')
    # the choices at PCA and at PCB, per face a code (bit 0: the top its second line, 1: the bottom its second, 2:
    # drawn: top above bottom), the values in registers with their tops flipped (unsigned compares): lines being
    # straight, the same codes at both ends → the same throughout; else cut where the two lines whose order
    # changed cross (but a tie at an end doesn't count: at PCA the code takes PCB's bit)
    FACES = (((0, 3), (1, 2), None), ((0, 5), (1, 3), F_LINTEL), ((0, 2), (1, 4), F_STEP))
    CA, CB_ = (0x6C, 0x6D, 0x6E), (0x68, 0x69, 0x6A)          # the codes at PCA, at PCB
    op, cut, same = L("pso"), L("psc"), L("pcq")
    def lt(x, y, yes):                                         # pair x < pair y (bank-1) → yes
        t = 0x20 | (x & 7); a.movrr0(t, y); a.movrr0(t + 1, y + 1); a.tsbm(x, t, 2); a.jmp(yes, cc="C")
    def code(base, f, reg):                                    # reg = face f's code from the values at base: the top
        (t0, t1), (u0, u1), _ = FACES[f]                       # the larger, the bottom the smaller, then in each branch
        T, U = (base + 2 * t0, base + 2 * t1), (base + 2 * u0, base + 2 * u1)   # drawn: the two chosen, compared
        def rest(top):
            k2, d2 = L("pk2"), L("pk2")
            lt(U[1], U[0], k2); drawn(top, U[0]); a.jmp(d2)
            a.label(k2); a.xr(reg, 2); drawn(top, U[1])
            a.label(d2)
        def drawn(top, bot):
            k3 = L("pk3"); lt(top, bot, k3); a.jmp(k3 + "x"); a.label(k3); a.xr(reg, 4); a.label(k3 + "x")
        k1, d1 = L("pk1"), L("pk1")
        a.ld(reg, 0)
        lt(T[0], T[1], k1); rest(T[0]); a.jmp(d1)
        a.label(k1); a.xr(reg, 1); rest(T[1])
        a.label(d1)
    def check(f):                                              # face f's codes differ → a tie, or the cut
        (t0, t1), (u0, u1), _ = FACES[f]; nf = L("pnf")
        b1(a, 0x65, CA[f]); a.movrr0(0x1C, CB_[f]); a.xorrr(0x65, 0x1C); a.an(0x65, 0xFF); a.jmp(nf, cc="NZ", neg=True)
        for bit in (1, 2, 4):
            nb = L("pnb"); b1(a, 0x57, 0x65); a.an(0x57, bit); a.jmp(nb, cc="NZ", neg=True)
            if bit == 1: a.ld(0x4C, t0); a.ld(0x4D, t1)
            elif bit == 2: a.ld(0x4C, u0); a.ld(0x4D, u1)
            else:                                              # drawn: the chosen bottom and top at PCA
                for r, (c0, c1), m in ((0x4C, (u0, u1), 2), (0x4D, (t0, t1), 1)):
                    k = L("pnd"); a.ld(r, c0); b1(a, 0x57, CA[f]); a.an(0x57, m); a.jmp(k, cc="NZ", neg=True); a.ld(r, c1); a.label(k)
            a.cal("TIE"); a.jmp(cut, cc="C", neg=True)
            a.an(0x5F, 0xFF); a.jmp(nb, cc="NZ", neg=True)
            a.xr(CA[f], bit)                                   # (at PCA: PCB's choice throughout)
            a.label(nb)
        a.label(nf)
    ld8(a, 0x64, SMODE); a.an(0x64, 0xFF); a.jmp(op, cc="NZ")
    a.ldw(0, PV); a.ldm(0x40, 0x47, ireg=0, bank1=True)       # a wall: lines 0 .. 3
    a.ldw(0, PW); a.ldm(0x50, 0x57, ireg=0, bank1=True)
    for r in range(4): a.xr(0x41 + 2 * r, 0x80); a.xr(0x51 + 2 * r, 0x80)
    code(0x40, 0, CA[0]); code(0x50, 0, CB_[0]); check(0); a.jmp(same)
    a.label(op)                                                # an opening: lines 0 .. 5
    a.ldw(0, PV); a.ldm(0x40, 0x47, ireg=0, bank1=True); a.ldm(0x48, 0x4B, ireg=0, bank1=True)
    a.ldw(0, PW); a.ldm(0x50, 0x57, ireg=0, bank1=True); a.ldm(0x58, 0x5B, ireg=0, bank1=True)
    for r in range(6): a.xr(0x41 + 2 * r, 0x80); a.xr(0x51 + 2 * r, 0x80)
    ld8(a, 0x64, SP_FF)
    for f, (_, _, flag_) in enumerate(FACES):
        nf = L("pfl")
        a.ld(CA[f], 0); a.ld(CB_[f], 0)
        if flag_ is not None: b1(a, 0x65, 0x64); a.an(0x65, flag_); a.jmp(nf, cc="NZ", neg=True)   # ($56: a value)
        code(0x40, f, CA[f]); code(0x50, f, CB_[f])
        a.label(nf)
    for f in range(3): check(f)
    a.jmp(same)
    a.label(cut)                                               # the parts: PCA .. k - 1, then k .. PCB
    kv = L("pkv"); ld8(a, 0x56, WSP); a.an(0x56, 0xFF); a.jmp(kv, cc="NZ")   # the first piece (the stack empty):
    ld8(a, 0x56, PCA); ld8(a, 0x57, SLO); a.movrr0(0x1C, 0x57); a.subrr(0x56, 0x1C); a.jmp(kv, cc="NZ")
    ld8(a, 0x56, PCB); ld8(a, 0x57, SHI); a.movrr0(0x1C, 0x57); a.subrr(0x56, 0x1C); a.jmp(kv, cc="NZ")
    for src, dst in ((PV, VA), (PW, VB)):                      # its ends' values kept for the parts
        a.ldw(0, src); a.ldm(0x40, 0x47, ireg=0, bank1=True); a.ldm(0x48, 0x4B, ireg=0, bank1=True)
        a.ldw(0, dst - 1); a.stm(0x40, 0x47, ireg=0, bank1=True); a.stm(0x48, 0x4B, ireg=0, bank1=True)
    a.label(kv)
    a.cal("CROSS2")
    ld8(a, 0x48, PCB); b1(a, 0x49, 0x5E); a.cal("PUSHI")      # (k, PCB) under (PCA, k - 1)
    b1(a, 0x48, 0x5E); a.sb(0x48, 1); ld8(a, 0x49, PCA); a.cal("PUSHI")
    a.rtn()
    a.label(same)
    a.ldw(0, DA - 1); a.stm(0x6C, 0x6E, ireg=0, bank1=True)   # the codes (at PCA) → DA, for what's drawn
    def rec(f):                                                # face f's record: its top and bottom lines' edges
        (t0, t1), (u0, u1), _ = FACES[f]
        a.ldw(2, REC[f] - 1)
        for c0, c1, m in ((t0, t1, 1), (u0, u1, 2)):
            k = L("pcf"); a.ld(0x6F, c0); b1(a, 0x57, CA[f]); a.an(0x57, m); a.jmp(k, cc="NZ", neg=True); a.ld(0x6F, c1); a.label(k)
            a.cal("EREC")
    op = L("pco")
    ld8(a, 0x56, SMODE); a.an(0x56, 0xFF); a.jmp(op, cc="NZ")
    rec(0)                                                     # a wall: max(T, yc), min(B, yf) (WCORN's rows: drawn or not)
    nd = L("pcn"); ld8(a, 0x56, DA); a.an(0x56, 4); a.jmp(nd, cc="NZ", neg=True)
    a.cal("FACE2_0")
    a.label(nd)
    a.jmp("WCORN")                                             # its corner lines
    a.label("PC_x"); a.rtn()
    # PUSHI: (bank-1 $49, $48) onto the work stack (first, last column)
    a.label("PUSHI")
    ld8(a, 0x56, WSP); b1(a, 0x57, 0x56); a.sb(0x57, WSMAX); a.jmp("RT_x", cc="C", neg=True)
    b1(a, 0x57, 0x56); a.shl(0x57, 1); a.ld(0x58, (WST - 1) & 0xFF); a.movrr0(0x1C, 0x57); a.addrr(0x58, 0x1C)
    a.movrr0(0x38, 0x58); a.ld(0x78, WST >> 8)
    b1(a, 0x4A, 0x49); b1(a, 0x4B, 0x48); a.stm(0x4A, 0x4B, ireg=0, bank1=True)
    a.sb(0x56, 0xFF); st8(a, 0x56, WSP); a.rtn()
    a.label(op)                                                # an opening: the lintel, the step; the child
    for f in (1, 2):                                           # (the records first, from the codes still in registers)
        nd = L("pcr"); b1(a, 0x57, CA[f]); a.an(0x57, 4); a.jmp(nd, cc="NZ", neg=True); rec(f); a.label(nd)
    nc = L("pcr"); ld8(a, 0x56, CRN); a.an(0x56, 0xFF); a.jmp(nc, cc="NZ", neg=True); a.cal("CREASES"); a.label(nc)
    for f in (1, 2):
        nd = L("pcl"); ld8(a, 0x56, DA + f); a.an(0x56, 4); a.jmp(nd, cc="NZ", neg=True)
        a.cal(f"FACE2_{f}")
        a.label(nd)
    ld8(a, 0x56, DA); b1(a, 0x57, 0x56); a.an(0x57, 4); a.jmp("PC_x", cc="NZ", neg=True)   # open: the child's
    ld8(a, 0x57, SPDEP); a.sb(0x57, MAXDEP); a.jmp("PC_x", cc="C", neg=True)              # (not from too deep)
    # CHADD: the child gets PCA .. PCB with these lines (descriptor addresses, values at both ends); merged with
    # the last span if it ends at PCA - 1 with the same lines. The child's top is line 0 or 3, its bottom 1 or 2
    # (the code's bits 0, 1): each its descriptor and its values at both ends
    (t0, t1), (u0, u1), _ = FACES[0]
    for (rd, rva, rvb), (c0, c1), m in (((0x42, 0x46, 0x48), (t0, t1), 1), ((0x44, 0x4A, 0x4C), (u0, u1), 2)):
        k = L("chp"); b1(a, 0x57, 0x56); a.an(0x57, m); a.jmp(k, cc="NZ")
        for c in (c0, c1):
            if c == c1: a.label(k)
            for r, base in ((rd, SRCP), (rva, PV), (rvb, PW)): a.ldw(0, base + 2 * c); a.ldm(r, r + 1, ireg=0, bank1=True)
            if c == c0: a.jmp(k + "x")
        a.label(k + "x")
    ld8(a, 0x40, PCA); ld8(a, 0x41, PCB)
    ld8(a, 0x4F, CHN); new = L("chn")
    assert CHE == 15
    ld8(a, 0x4E, SPDEP); a.sb(0x4E, 0xFF)                     # the child's depth
    def entry(n_b1, off):                                      # $58 = the low byte of CHS + 15 (n - off) - 1
        b1(a, 0x56, n_b1); a.ld(0x57, 0); a.shl16(0x56, 0x57, 4)
        a.movrr0(0x1C, n_b1); a.subrr(0x56, 0x1C)                                       # 15 n (< 256)
        a.ld(0x58, (CHS - CHE * off - 1) & 0xFF); a.movrr0(0x1C, 0x56); a.addrr(0x58, 0x1C)
    a.an(0x4F, 0xFF); a.jmp(new, cc="NZ", neg=True)
    entry(0x4F, 1); a.movrr0(0x38, 0x58); a.ld(0x78, CHS >> 8)
    a.ld_io(0x1C, 0, 2); a.movrr(0x56, 0x1C); a.sb(0x56, 0xFF); a.movrr0(0x1C, 0x40); a.subrr(0x56, 0x1C); a.jmp(new, cc="NZ")   # hi + 1 = PCA
    for k, r in ((3, 0x42), (4, 0x43), (5, 0x44), (6, 0x45), (15, 0x4E)):
        a.ld_io(0x1C, 0, k); a.movrr(0x56, 0x1C); a.movrr0(0x1C, r); a.subrr(0x56, 0x1C); a.jmp(new, cc="NZ")
    for k, r in ((2, 0x41), (9, 0x48), (10, 0x49), (13, 0x4C), (14, 0x4D)):   # merged: hi, the values at hi
        a.movrr0(0x1C, r); a.st_io(0x1C, 0, k)
    a.rtn()
    a.label(new)
    b1(a, 0x56, 0x4F); a.sb(0x56, CHMAX); a.jmp("PC_x", cc="C", neg=True)
    entry(0x4F, 0); a.movrr0(0x38, 0x58); a.ld(0x78, CHS >> 8)
    a.stm(0x40, 0x47, ireg=0, bank1=True); a.stm(0x48, 0x4E, ireg=0, bank1=True)
    a.sb(0x4F, 0xFF); st8(a, 0x4F, CHN)
    a.rtn()

    # --- SPANS2: the side (SRCP[2..5], SMODE, NLN, SP_KC) within every span of the window CW
    a.label("SPANS2")
    a.ld(0x48, 0); st8(a, 0x48, CHN)
    sl, dn, nb, sp = L("s2l"), L("s2d"), L("s2n"), L("s2p")
    ld_ptr(a, 0x48, CW)
    a.label(nb)                                                # the block at $48:$49: n, the next, its spans
    set_ireg(a, 0, 0x48, 0x49); a.ldm(0x4A, 0x4C, ireg=0, bank1=True)
    a.movrr(0x48, 0x38); b1(a, 0x49, 0x78); st_ptr(a, 0x48, SPCUR); st8(a, 0x4A, SPCNT); st_ptr(a, 0x4B, SPNXT)
    a.label(sl)
    ld8(a, 0x56, SPCNT); a.an(0x56, 0xFF); a.jmp(sp, cc="NZ"); ld_ptr(a, 0x48, SPNXT)
    b1(a, 0x56, 0x49); a.an(0x56, 0xFF); a.jmp(nb, cc="NZ"); a.jmp(dn)                 # the block's next; none: done
    a.label(sp); a.sb(0x56, 1); st8(a, 0x56, SPCNT)
    ld_ptr(a, 0x48, SPCUR); set_ireg(a, 0, 0x48, 0x49); a.ldm(0x40, 0x41, ireg=0, bank1=True)   # lo, hi
    a.movrr(0x42, 0x38); b1(a, 0x43, 0x78)                     # the top's descriptor
    b1(a, 0x44, 0x42); b1(a, 0x45, 0x43); a.sb(0x44, (-LDESC) & 0xFF); sk = L("s2a"); a.jmp(sk, cc="C"); a.sb(0x45, 0xFF); a.label(sk)
    b1(a, 0x46, 0x44); b1(a, 0x47, 0x45); a.sb(0x46, (-LDESC - 1) & 0xFF); sk = L("s2b"); a.jmp(sk, cc="C"); a.sb(0x47, 0xFF); a.label(sk)
    st_ptr(a, 0x46, SPCUR)                                     # the next span
    ld_ptr(a, 0x74, SP_KC); _umax(a, 0x40, 0x74); _umin(a, 0x41, 0x75)   # (first: a miss skips the rest)
    a.movrr0(0x1C, 0x40); b1(a, 0x56, 0x41); a.subrr(0x56, 0x1C); a.jmp(sl, cc="C")   # hi < lo: none
    set_ireg(a, 0, 0x42, 0x43)
    a.ld_io(0x1C, 0, 2 * LDESC); a.movrr(0x56, 0x1C); st8(a, 0x56, SPDEP)   # the span's depth
    a.ldw(0, SRCP - 1); a.stm(0x42, 0x45, ireg=0, bank1=True)  # T, B
    st8(a, 0x40, SLO); st8(a, 0x41, SHI)
    b1(a, 0x65, 0x40); b1(a, 0x66, 0x41); a.cal("VALS2")     # (the first piece: the whole stretch, its values
                                                               # straight into PV, PW; VA, VB only if it's cut)
    a.ld(0x56, 0); st8(a, 0x56, WSP); st8(a, 0x40, PCA); st8(a, 0x41, PCB); a.cal("PIECE0")
    il = L("s2i"); a.label(il)                                 # the next interval
    ld8(a, 0x58, WSP); a.an(0x58, 0xFF); a.jmp(sl, cc="NZ", neg=True)
    a.sb(0x58, 1); st8(a, 0x58, WSP); a.shl(0x58, 1); a.movrr0(0x00, 0x58)
    a.ldw(0, WST); a.ldm_ro(0x48, 0x00, 2, ireg=0)
    st8(a, 0x48, PCA); st8(a, 0x49, PCB)
    a.cal("PIECE"); a.jmp(il)
    a.label(dn); a.rtn()

    # --- MKWIN (in b): the child window at AWPT from its spans (CHN > 0): n, then each span's lo, hi and its two
    #     lines' descriptors (copied). Carry set: no room. Bank-1 $4E:$4F = the window; AWPT moves past it.
    h = b
    h.label("MKWIN")
    assert WSPAN == 21
    ld8(h, 0x64, CHN)
    b1(h, 0x56, 0x64); h.ld(0x57, 0); h.shl16(0x56, 0x57, 4)                 # 16 n
    b1(h, 0x58, 0x64); h.shl(0x58, 2); h.movrr0(0x1C, 0x58); h.addrr(0x56, 0x1C); sk = L("mka"); h.jmp(sk, cc="C", neg=True); h.sb(0x57, 0xFF); h.label(sk)
    h.movrr0(0x1C, 0x64); h.addrr(0x56, 0x1C); sk = L("mkc"); h.jmp(sk, cc="C", neg=True); h.sb(0x57, 0xFF); h.label(sk)
    h.sb(0x56, 0xFD); sk = L("mkb"); h.jmp(sk, cc="C"); h.sb(0x57, 0xFF); h.label(sk)   # size = 21 n + 3
    h.movrr0(0x2C, 0x56); h.movrr0(0x2D, 0x57)
    ld_ptr(h, 0x4E, AWPT); st_ptr(h, 0x4E, CHW)
    h.movrr0(0x1C, 0x4E); h.movrr0(0x1D, 0x4F); add16(h, 0x1C, 0x2C); h.movrr(0x68, 0x1C); h.movrr(0x69, 0x1D)   # end
    b1(h, 0x62, 0x68); b1(h, 0x63, 0x69)
    ld16(h, 0x1E, ARENA_END); sub16(h, 0x1E, 0x1C)
    room = L("mkr"); N.isneg(h, 0x1E); h.jmp(room, cc="NZ", neg=True); h.stc(); h.rtn()
    h.label(room)
    ld_ptr(h, 0x48, CHW); set_ireg(h, 2, 0x48, 0x49); h.sbw(2, 1)
    h.ld(0x65, 0); h.ld(0x66, 0); h.stm(0x64, 0x66, ireg=2, bank1=True)           # n, no next
    h.ldw(1, CHS)
    lp = L("mkl"); h.label(lp)
    h.ldm(0x40, 0x47, ireg=1, bank1=True); h.ldm(0x48, 0x4E, ireg=1, bank1=True)   # lo, hi, sources, values, depth
    h.stm(0x40, 0x41, ireg=2, bank1=True)
    for src, va, vb in ((0x42, 0x46, 0x48), (0x44, 0x4A, 0x4C)):   # a descriptor anchored at lo, hi
        set_ireg(h, 0, src, src + 1); h.ldm(0x58, 0x5D, ireg=0, bank1=True)        # (its Ls, flags: $5B..$5D)
        b1(h, 0x68, 0x40); b1(h, 0x69, va); b1(h, 0x6A, va + 1); b1(h, 0x6B, 0x5B); b1(h, 0x6C, 0x5C); b1(h, 0x6D, 0x5D)
        b1(h, 0x65, 0x41); b1(h, 0x66, vb); b1(h, 0x67, vb + 1)
        h.stm(0x68, 0x6D, ireg=2, bank1=True); h.stm(0x65, 0x67, ireg=2, bank1=True)
    h.stm(0x4E, 0x4E, ireg=2, bank1=True)
    h.sb(0x64, 1); h.jmp(lp, cc="NZ")
    st_ptr(h, 0x62, AWPT)
    ld_ptr(h, 0x4E, CHW); h.clc(); h.rtn()



def emit_draw_side(a):
    """DRAWSIDE: given SIDE has filled SP_*, the wall: its lines yf, yc (OWNL) within the window's spans
    (SPANS2). DRAWPORTAL: an opening's lines, its child window's spans found (SPANS2: CHN, CHS). A side's lines
    being one depth profile scaled by heights, their order is the heights': SRCP 2, 3 are the inner floor and
    ceiling (the child's: the far ones for a step, a lintel), 4, 5 the outer (needed only for a step or lintel)."""
    def srcp():
        for k, adr in enumerate((OWN, OWN + LDESC, OWN, OWN + LDESC)):
            a.ld(0x48 + 2 * k, adr & 0xFF); a.ld(0x49 + 2 * k, adr >> 8)
        a.ldw(0, SRCP + 4 - 1); a.stm(0x48, 0x4F, ireg=0, bank1=True)
    a.label("DRAWSIDE")
    a.ld(0x64, 2); a.cal("OWNL"); srcp()
    a.ld(0x48, 0); st8(a, 0x48, SMODE); a.ld(0x48, 4); st8(a, 0x48, NLN)
    ld_ptr(a, 0x48, SP_RUN); st_ptr(a, 0x48, RUNV)
    a.jmp("SPANS2")
    a.label("DRAWPORTAL")
    e4 = L("de4")
    a.ld(0x48, 1); st8(a, 0x48, SMODE); a.ld(0x48, 4); st8(a, 0x48, NLN); a.cal("CRLIST")
    ld8(a, 0x56, SP_FF); a.an(0x56, F_LINTEL | F_STEP); a.jmp(e4, cc="NZ")
    a.ld(0x64, 2); a.cal("OWNL"); srcp(); a.jmp("SPANS2")  # no lintel, no step: the own lines bound the child
    a.label(e4)
    a.ld(0x48, 6); st8(a, 0x48, NLN)
    a.ld(0x64, 4); a.cal("OWNL")                               # the lines' order is the heights': slots 2, 3 the inner
    for k in range(4): a.ld(0x48 + 2 * k, (OWN + LDESC * k) & 0xFF); a.ld(0x49 + 2 * k, OWN >> 8)   # floor, ceiling
    ld8(a, 0x56, SP_FF)                                        # (the child's), 4, 5 the outer ones
    for f, i, o in ((F_STEP, 0x48, 0x4C), (F_LINTEL, 0x4A, 0x4E)):     # a step: the far floor inner; a lintel: the
        nx = L("dsl"); b1(a, 0x57, 0x56); a.an(0x57, f); a.jmp(nx, cc="NZ", neg=True)   # far ceiling
        b1(a, 0x58, i); b1(a, i, o); b1(a, o, 0x58)
        a.label(nx)
    a.ldw(0, SRCP + 4 - 1); a.stm(0x48, 0x4F, ireg=0, bank1=True); a.jmp("SPANS2")


def emit_depth(a):
    """DEPTH: OWNL for a side whose lines are all level: the first bank-1 $64 lines (heights SP_HTS) → OWN, from
    one depth profile. w = 1/z is affine in X, and line i is Y = 128 +- 2^((LH_i)/256) w / 4, so with
    LW(k) = log w at column k's centre and LD = log |dw / dk|: v = 128 +- EXP(LH_i + LW(k) - 512) at k_lo, k_hi and
    Ls_i = LH_i + LD - 512, falling = (E - 16 h_i < 0) xor (w falls). w is scaled to the side: the nearer end's 32768
    (2^15; OFS = G_max - 15 * 256 the log of its unit), the other's EXP(15 * 256 - |G_a - G_b|).
    Uses I0, $00..$05, $0A, $0B, $1C..$1F, $40..$4E, $50, $51, $52, $53, $56..$5C, $62, $63, $66..$6D."""
    a.label("DEPTH")
    st8(a, 0x64, OCNT)
    a.ldw(0, SP_X0); a.ldm(0x20, 0x23, ireg=0, bank1=False)    # X0, X1 (b0 $20..$23; kept)
    a.movrr(0x50, 0x22); a.movrr(0x51, 0x23); a.subm(0x50, 0x20, 2)
    a.movrr0(0x00, 0x50); a.movrr0(0x01, 0x51); a.cal("LOG"); a.movrr(0x42, 0x02); a.movrr(0x43, 0x03)   # log dX
    ld_ptr(a, 0x40, SP_KC)                                     # k_lo, k_hi
    ld_ptr(a, 0x44, SP_G + 2); ld_ptr(a, 0x46, SP_G)           # G_a (left: end 1), G_b (right: end 0)
    inc, dd = L("dpi"), L("dpd")
    b1(a, 0x4A, 0x46); b1(a, 0x4B, 0x47); a.movrr0(0x0A, 0x44); a.movrr0(0x0B, 0x45); a.subm(0x4A, 0x0A, 2)   # G_b - G_a
    b1(a, 0x52, 0x46); b1(a, 0x53, 0x47)                       # (G_max = G_b)
    a.ld(0x66, 0); a.bit_i(0x4B, 0x80); a.jmp(inc, cc="NZ")
    a.ld(0x66, 1)                                              # $66: w falls (G_b < G_a)
    b1(a, 0x4A, 0x44); b1(a, 0x4B, 0x45); a.movrr0(0x0A, 0x46); a.movrr0(0x0B, 0x47); a.subm(0x4A, 0x0A, 2)   # G_a - G_b
    b1(a, 0x52, 0x44); b1(a, 0x53, 0x45)                       # (G_max = G_a)
    a.label(inc)
    a.sb(0x53, 15)                                             # OFS = G_max - 3840
    a.ld0(0x02, 0); a.ld0(0x03, 15); a.subm0(0x02, 0x4A, 2); a.cal("EXP")   # the far end's w: 2^15 2^(-|dG| / 256)
    a.movrr(0x44, 0x00); a.movrr(0x45, 0x01)                   # $44: w small
    a.ld(0x48, 0); a.ld(0x49, 0x80); a.subm(0x48, 0x00, 2)     # dw = 2^15 - w small
    flat, lines = L("dpf"), L("dpl")
    a.ld(0x67, 0)
    b1(a, 0x56, 0x48); a.movrr0(0x1C, 0x49); a.orrr(0x56, 0x1C); a.jmp(flat, cc="NZ", neg=True)
    a.movrr0(0x00, 0x48); a.movrr0(0x01, 0x49); a.cal("LOG"); a.movrr(0x4A, 0x02); a.movrr(0x4B, 0x03)   # log dw
    for k, lw, near_small in ((0, 0x62, 0), (1, 0x6A, 1)):    # LW at k_lo (from X0), k_hi (from X1)
        z, big, lg = L("dpz"), L("dpb"), L("dpg")
        b1(a, 0x56, 0x40 + k); a.ld(0x57, 0); a.shl16(0x56, 0x57, 4)
        sk = L("dpk"); a.sb(0x56, 0xF8); a.jmp(sk, cc="C"); a.sb(0x57, 0xFF); a.label(sk)   # centre 16 k + 8
        if k == 0:
            b1(a, 0x50, 0x56); b1(a, 0x51, 0x57); a.subm(0x50, 0x20, 2)                       # t = centre - X0
        else:
            a.movrr(0x50, 0x22); a.movrr(0x51, 0x23); a.movrr0(0x00, 0x56); a.movrr0(0x01, 0x57)
            a.subm(0x50, 0x00, 2)                                                              # t = X1 - centre
        b1(a, 0x56, 0x50); a.movrr0(0x1C, 0x51); a.orrr(0x56, 0x1C); a.jmp(z, cc="NZ", neg=True)
        a.movrr0(0x00, 0x50); a.movrr0(0x01, 0x51); a.cal("LOG")
        a.addm0(0x02, 0x4A, 2); a.subm0(0x02, 0x42, 2); a.cal("EXP")                        # dw t / dX
        if near_small == 0: a.an(0x66, 0xFF); a.jmp(big, cc="NZ")                          # left, w rising: small + .
        else: a.an(0x66, 0xFF); a.jmp(big, cc="NZ", neg=True)                              # right, w falling: small + .
        b1(a, 0x48, 0x44); b1(a, 0x49, 0x45); a.addm(0x48, 0x00, 2); a.jmp(lg)
        a.label(big); a.ld(0x48, 0); a.ld(0x49, 0x80); a.subm(0x48, 0x00, 2)
        a.label(lg)
        a.movrr0(0x00, 0x48); a.movrr0(0x01, 0x49); a.cal("LOG"); a.addm0(0x02, 0x52, 2)
        a.movrr(lw, 0x02); a.movrr(lw + 1, 0x03); a.jmp(z + "x")
        a.label(z); ld_ptr(a, lw, SP_G + 2 - 2 * k)                                           # at the end: its G
        a.label(z + "x")
    a.movrr0(0x02, 0x4A); a.movrr0(0x03, 0x4B); a.addm0(0x02, 0x52, 2); a.subm0(0x02, 0x42, 2); a.ad(0x03, 2)
    a.movrr(0x4A, 0x02); a.movrr(0x4B, 0x03)                   # LD = log dw + OFS - log dX + 1024 - 512
    b1(a, 0x42, 0x6A); b1(a, 0x43, 0x6B); a.jmp(lines)          # LW at k_hi → $42
    a.label(flat)
    a.ld(0x67, 1); ld_ptr(a, 0x62, SP_G); ld_ptr(a, 0x42, SP_G)   # w level: both ends' G
    a.label(lines)
    a.sb(0x4B, 0xFE)                                           # LD + 512 (each line's log less 512: Ls = that + LD)
    a.ldw(2, OWN - 1)                                          # the descriptors, field by field through I2 (in order:
    for i in range(4):                                         # c_a, v_a, Ls, flags, c_b, v_b; LOG / EXP leave I2)
        if i == 2: ld8(a, 0x56, OCNT); a.sb(0x56, 2); a.jmp("RT_x", cc="NZ", neg=True)
        ld8(a, 0x4E, SP_HTS + i); _lh_ir0(a, 0x4E)
        a.ldm(0x52, 0x54, ireg=0, bank1=True)                  # log |E - 16 h|, E - 16 h < 0 ($52:$53 aligned with $02:$03)
        a.sb(0x53, 2)                                          # (less 512: v's quarter pixels)
        a.st_inc(0x40, 2)                                      # c_a = k_lo
        for lw in (0x62, 0x42):
            ng, st = L("dpn"), L("dps")
            a.movrr0(0x02, 0x52); a.movrr0(0x03, 0x53); a.addm0(0x02, lw, 2); a.cal("EXP")
            a.ld(0x48, 128); a.ld(0x49, 0)
            a.an(0x54, 0xFF); a.jmp(ng, cc="NZ")
            a.addm(0x48, 0x00, 2); a.jmp(st)
            a.label(ng); a.subm(0x48, 0x00, 2)
            a.label(st); a.stm(0x48, 0x49, ireg=2, bank1=True)  # v_a, v_b
            if lw == 0x62:
                a.movrr0(0x02, 0x52); a.movrr0(0x03, 0x53); a.addm0(0x02, 0x4A, 2)
                a.stm(0x02, 0x03, ireg=2, bank1=False)         # Ls
                fd = L("dfd")
                a.ld(0x6D, 2); a.an(0x67, 0xFF); a.jmp(fd, cc="NZ")
                b1(a, 0x6D, 0x54); a.an(0x66, 0xFF); a.jmp(fd, cc="NZ", neg=True)
                a.ld(0x6D, 1); a.movrr0(0x1C, 0x54); a.subrr(0x6D, 0x1C)                       # w falls: flip
                a.label(fd)
                a.st_inc(0x6D, 2); a.st_inc(0x41, 2)           # flags, c_b = k_hi
    a.rtn()


def emit_walk(a, j=None):
    """WALK: each zone once, over all its windows (freezonemerge.py), in the camera zone's order (ZORD): the
    camera's first (the root window); one with windows waiting (ZH) is walked over their chain; an opening's child
    window joins its far zone's chain. A window for a zone at or before the current one in the order (the order
    wrong for this pose) walks it again: the loop goes back to it (ZRS)."""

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

    def at(r, base, k=1):                                      # I0 = base + k r (r bank-1; k = 1 or 2; in one page)
        if k == 2: b1(a, 0x58, r); a.shl(0x58, 1); r = 0x58
        a.movrr0(0x38, r); a.ad(0x38, base & 0xFF); a.ld(0x78, base >> 8)

    a.label("WALK")
    # --- 1. The order: the camera zone's (ZORD) → ZPO, each zone's index → ZPI; no windows waiting
    a.ldm_fill(0x48, 0x4F, 0)
    a.ldw(2, ZH - 1)
    for _ in range(NZMAX // 4): a.stm(0x48, 0x4F, ireg=2, bank1=True)
    a.ldw(2, LOAT - 1)
    for _ in range(13): a.stm(0x48, 0x4F, ireg=2, bank1=True)
    ld8(a, 0x40, ZCAM); b1(a, 0x56, 0x40); a.shl(0x56, 1); a.movrr0(0x38, 0x56); a.ad(0x38, ZORD & 0xFF)
    a.ld(0x78, ZORD >> 8); a.ld_io(0x1C, 0, 0); a.movrr(0x48, 0x1C); a.ld_io(0x1C, 0, 1); a.movrr(0x49, 0x1C)
    ld8(a, 0x42, ZNZ); st8(a, 0x42, ZNP)
    at(0x40, ZJF); a.ld_io(0x1C, 0, 0); a.movrr(0x56, 0x1C); st8(a, 0x56, JON)     # joining, from this camera zone?
    set_ireg(a, 1, 0x48, 0x49); a.ld(0x41, 0)
    lp = L("zo"); a.label(lp)
    a.ldm(0x40, 0x40, ireg=1, bank1=True)                      # the zone at index $41
    at(0x41, ZPO); a.movrr0(0x1C, 0x40); a.st_io(0x1C, 0, 0)
    at(0x40, ZPI); a.movrr0(0x1C, 0x41); a.st_io(0x1C, 0, 0)
    a.sb(0x41, 0xFF); a.sb(0x42, 1); a.jmp(lp, cc="NZ")

    # --- 2. The zones in that order, the camera's first (the root window), each walked over its chain
    zl, znx, zdone = L("zl"), L("zn"), L("zd")
    ld8(a, 0x40, ZCAM); at(0x40, ZH, 2)
    a.ld0(0x1C, ARENA & 0xFF); a.st_io(0x1C, 0, 0); a.ld0(0x1C, ARENA >> 8); a.st_io(0x1C, 0, 1)
    a.ld(0x56, 0); st8(a, 0x56, ZP)
    a.ld(0x56, 1); st8(a, 0x56, ZPEND)
    a.ld(0x56, 4 * NZMAX); st8(a, 0x56, ZCAP)
    a.label(zl)
    ld8(a, 0x57, ZP); at(0x57, ZPO); a.ld_io(0x1C, 0, 0); a.movrr(0x40, 0x1C)
    at(0x40, ZH, 2); a.ld_io(0x1C, 0, 0); a.movrr(0x48, 0x1C); a.ld_io(0x1C, 0, 1); a.movrr(0x49, 0x1C)
    b1(a, 0x56, 0x49); a.an(0x56, 0xFF); a.jmp(znx, cc="NZ", neg=True)            # nothing waiting
    a.ld0(0x1C, 0); a.st_io(0x1C, 0, 1)                                           # (taken)
    ld8(a, 0x56, ZPEND); a.sb(0x56, 1); st8(a, 0x56, ZPEND)
    st_ptr(a, 0x48, CW); a.ld(0x56, 0xFF); st8(a, 0x56, ZRS)
    one = L("z1")                                              # (one window of one span: nothing to join)
    set_ireg(a, 0, 0x48, 0x49); a.ld_io(0x1C, 0, 2); a.movrr(0x56, 0x1C); a.ld_io(0x1C, 0, 0); a.movrr(0x57, 0x1C)
    a.xr(0x57, 1); a.movrr0(0x1C, 0x57); a.orrr(0x56, 0x1C); a.jmp(one, cc="NZ", neg=True)
    ld8(a, 0x56, JON); a.an(0x56, 0xFF); a.jmp(one, cc="NZ", neg=True)                # (not from this camera zone)
    st8(a, 0x40, JZ); a.cal("ZJOIN"); ld8(a, 0x40, JZ)
    a.label(one)
    ld8(a, 0x56, ZCAP); a.sb(0x56, 1); a.jmp("WK_x", cc="NZ", neg=True); st8(a, 0x56, ZCAP)   # (a bound on cycles)
    _enter_zone(a, 0x40)
    a.an(0x75, 0xFF); a.jmp(zdone, cc="NZ", neg=True)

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
    # The child window: the opening's open pieces (SPANS: CHN of them, CHS); none, or no room → no child
    ld8(a, 0x56, CHN); a.an(0x56, 0xFF); a.jmp("WK_n", cc="NZ", neg=True)
    a.cal("MKWIN"); a.jmp("WK_n", cc="C")                      # $4E:$4F = the child window
    ld8(a, 0x40, SP_FAR)                                       # joins the far zone's chain (first)
    at(0x40, ZH, 2); a.ld_io(0x1C, 0, 0); a.movrr(0x4C, 0x1C); a.ld_io(0x1C, 0, 1); a.movrr(0x4D, 0x1C)
    a.movrr0(0x1C, 0x4E); a.st_io(0x1C, 0, 0); a.movrr0(0x1C, 0x4F); a.st_io(0x1C, 0, 1)
    set_ireg(a, 0, 0x4E, 0x4F); a.movrr0(0x1C, 0x4C); a.st_io(0x1C, 0, 1); a.movrr0(0x1C, 0x4D); a.st_io(0x1C, 0, 2)
    old = L("zo"); a.an(0x4D, 0xFF); a.jmp(old, cc="NZ")                            # a zone newly waiting
    ld8(a, 0x56, ZPEND); a.sb(0x56, 0xFF); st8(a, 0x56, ZPEND); a.label(old)
    at(0x40, ZPI); a.ld_io(0x1C, 0, 0); a.movrr(0x56, 0x1C)    # walked already (not after this zone)? again
    ld8(a, 0x57, ZP); a.movrr0(0x1C, 0x56); a.subrr(0x57, 0x1C); a.jmp("WK_n", cc="C")   # ZP < its index: to come
    ld8(a, 0x57, ZRS); a.movrr0(0x1C, 0x56); b1(a, 0x58, 0x57); a.subrr(0x58, 0x1C); a.jmp("WK_n", cc="C")   # min
    st8(a, 0x56, ZRS)

    # --- Next side in current zone ---
    a.label("WK_n")
    a.movrr0(0x38, 0x72); b1(a, 0x78, 0x73)                   # restore IR0
    a.sb(0x75, 1); a.jmp("WK_l", cc="NZ")

    a.label(zdone)                                             # the next zone: back to a restart, else on
    ld8(a, 0x56, ZRS); b1(a, 0x57, 0x56); a.xr(0x57, 0xFF); a.jmp(znx, cc="NZ", neg=True)
    st8(a, 0x56, ZP); a.jmp(zl)
    a.label(znx)
    ld8(a, 0x56, ZPEND); a.an(0x56, 0xFF); a.jmp("WK_x", cc="NZ", neg=True)        # none waiting: done
    ld8(a, 0x57, ZP); a.sb(0x57, 0xFF); st8(a, 0x57, ZP)
    ld8(a, 0x56, ZNP); a.movrr0(0x1C, 0x57); a.subrr(0x56, 0x1C); a.jmp("WK_x", cc="NZ", neg=True); a.jmp(zl)

    a.label("WK_x"); a.rtn()

    # --- ZJOIN (in j): the window CW's spans joined where one continues another (see JL)
    a = j or a
    a.label("ZJOIN")
    blk, sp, nxt, col, rt, clr = L("jb"), L("js"), L("jn"), L("jc"), L("jr"), L("jz")
    a.ld(0x5C, 0); a.ldw(2, JL - 1); ld_ptr(a, 0x42, CW)
    a.label(blk)                                               # collect: each span's address, lo, hi + 1 → JL (I2)
    set_ireg(a, 0, 0x42, 0x43); a.ldm(0x44, 0x46, ireg=0, bank1=True)              # n, the next block
    a.movrr(0x48, 0x38); b1(a, 0x49, 0x78)
    a.label(sp)
    b1(a, 0x56, 0x5C); a.sb(0x56, JLMAX); a.jmp(col, cc="C", neg=True)              # (full: no more)
    set_ireg(a, 0, 0x48, 0x49); a.ldm(0x4A, 0x4B, ireg=0, bank1=True); a.sb(0x4B, 0xFF)   # lo, hi + 1
    a.stm(0x48, 0x4B, ireg=2, bank1=True); a.sb(0x5C, 0xFF)
    a.movrr0(0x38, 0x4A); a.ad(0x38, LOAT & 0xFF); a.ld(0x78, LOAT >> 8)
    sk = L("jo"); a.ld_io(0x1C, 0, 0); a.movrr(0x56, 0x1C); a.an(0x56, 0xFF); a.jmp(sk, cc="NZ")   # (the first only)
    a.movrr0(0x1C, 0x5C); a.st_io(0x1C, 0, 0); a.label(sk)
    a.sb(0x48, 0x100 - WSPAN); sk = L("jk"); a.jmp(sk, cc="C"); a.sb(0x49, 0xFF); a.label(sk)
    a.sb(0x44, 1); a.jmp(sp, cc="NZ")
    b1(a, 0x42, 0x45); b1(a, 0x43, 0x46); b1(a, 0x56, 0x46); a.an(0x56, 0xFF); a.jmp(blk, cc="NZ")
    a.label(col)
    st8(a, 0x5C, JN)
    b1(a, 0x56, 0x5C); a.sb(0x56, 2); a.jmp(clr, cc="C")                           # fewer than 2: nothing
    oi, again, ni, fail, nx = L("ji"), L("ja"), L("jx"), L("jf"), L("jy")
    a.ldw(1, JL)
    a.label(oi)                                                # each span P: one starting at its hi + 1? (then the work)
    a.ldm(0x48, 0x4B, ireg=1, bank1=True)
    a.movrr0(0x38, 0x4B); a.ad(0x38, LOAT & 0xFF); a.ld(0x78, LOAT >> 8); a.ld_io(0x1C, 0, 0)
    a.movrr(0x56, 0x1C); a.an(0x56, 0xFF); a.jmp(nx, cc="NZ", neg=True)
    st_ptr(a, 0x48, JP); st8(a, 0x5C, JI); a.movrr(0x56, 0x39); b1(a, 0x57, 0x79); st_ptr(a, 0x56, JS)
    a.label(again)
    ld_ptr(a, 0x48, JP); set_ireg(a, 0, 0x48, 0x49); a.ldm(0x4A, 0x4B, ireg=0, bank1=True)   # P's lo, hi
    b1(a, 0x56, 0x4A); a.xr(0x56, 0xFF); a.jmp(ni, cc="NZ", neg=True)               # P empty
    a.sb(0x4B, 0xFF)                                                               # hi + 1: a span starting there?
    a.movrr0(0x38, 0x4B); a.ad(0x38, LOAT & 0xFF); a.ld(0x78, LOAT >> 8); a.ld_io(0x1C, 0, 0); a.movrr(0x56, 0x1C)
    a.an(0x56, 0xFF); a.jmp(ni, cc="NZ", neg=True)
    a.sb(0x56, 1); a.shl(0x56, 2)
    a.movrr0(0x38, 0x56); a.ad(0x38, JL & 0xFF); a.ld(0x78, JL >> 8); a.ldm(0x48, 0x49, ireg=0, bank1=True)
    set_ireg(a, 0, 0x48, 0x49); a.ld_io(0x1C, 0, 0); a.movrr(0x56, 0x1C)           # Q still starts there? (not empty)
    a.movrr0(0x1C, 0x4B); a.subrr(0x56, 0x1C); a.jmp(ni, cc="NZ")
    st_ptr(a, 0x48, JQ)
    def near(adr):                                             # $48:$49 within JTOL of the 2 bytes at adr, else fail
        a.ldw(0, adr); a.ldm(0x00, 0x01, ireg=0, bank1=False); a.subm(0x48, 0x00, 2)
        a.sb(0x48, 0x100 - JTOL); sk = L("jt"); a.jmp(sk, cc="C"); a.sb(0x49, 0xFF); a.label(sk)   # + JTOL
        b1(a, 0x56, 0x49); a.an(0x56, 0xFF); a.jmp(fail, cc="NZ")
        b1(a, 0x56, 0x48); a.sb(0x56, 2 * JTOL + 1); a.jmp(fail, cc="C", neg=True)
    def pdesc(d):                                              # P's line d: c_a $47; v_a, Ls, flags, c_b, v_b $48..
        ld_ptr(a, 0x56, JP); set_ireg(a, 0, 0x56, 0x57); a.adw(0, d)
        a.ldm(0x47, 0x47, ireg=0, bank1=True); a.ldm(0x48, 0x4F, ireg=0, bank1=True)
    for d in (2, 2 + LDESC):                                   # each line: P's (extended) through Q's at both ends?
        flat, both = L("jl"), L("jb2")
        ld_ptr(a, 0x56, JQ); set_ireg(a, 0, 0x56, 0x57); a.adw(0, d)
        a.ldm(0x50, 0x57, ireg=0, bank1=True); a.ldm(0x58, 0x58, ireg=0, bank1=True)   # Q: c_a, v_a, Ls, flags, c_b, v_b
        b1(a, 0x5E, 0x57); b1(a, 0x5F, 0x58)
        st8(a, 0x50, JCA); st_ptr(a, 0x51, JV); st8(a, 0x56, JCB); st_ptr(a, 0x5E, JV2)
        b1(a, 0x5B, 0x55)                                      # (Q's flags)
        pdesc(d)
        b1(a, 0x56, 0x4C); a.movrr0(0x1C, 0x5B); a.xorrr(0x56, 0x1C); a.jmp(fail, cc="NZ")   # flags differ
        b1(a, 0x56, 0x4C); a.an(0x56, 2); a.jmp(flat, cc="NZ")
        a.movrr0(0x02, 0x53); a.movrr0(0x03, 0x54); b1(a, 0x42, 0x4A); b1(a, 0x43, 0x4B); a.subm(0x42, 0x02, 2)
        a.sb(0x42, 0x100 - JLS); sk = L("jls"); a.jmp(sk, cc="C"); a.sb(0x43, 0xFF); a.label(sk)   # slopes within JLS
        b1(a, 0x56, 0x43); a.an(0x56, 0xFF); a.jmp(fail, cc="NZ")
        b1(a, 0x56, 0x42); a.sb(0x56, 2 * JLS + 1); a.jmp(fail, cc="C", neg=True)
        ld8(a, 0x56, JCA); a.movrr0(0x1C, 0x47); a.subrr(0x56, 0x1C); a.cal("EVALX"); near(JV)   # at Q's lo
        a.jmp(both)
        a.label(flat); near(JV)                                # flat: the same value
        a.label(both)
    # joined: P takes Q's hi, its lines' c_b, v_b; the shallower depth; Q empty
    ld_ptr(a, 0x56, JQ); set_ireg(a, 0, 0x56, 0x57)
    offs8 = (1, 8, 9, 10, 8 + LDESC, 9 + LDESC, 10 + LDESC, 2 * LDESC + 2)
    for k, o in enumerate(offs8): a.ld_io(0x1C, 0, o); a.movrr(0x48 + k, 0x1C)
    a.ld0(0x1C, 0xFF); a.st_io(0x1C, 0, 0)
    ld_ptr(a, 0x56, JP); set_ireg(a, 0, 0x56, 0x57)
    a.ld_io(0x1C, 0, 2 * LDESC + 2); a.movrr(0x56, 0x1C)       # depth: the smaller
    b1(a, 0x57, 0x4F); a.movrr0(0x1C, 0x56); a.subrr(0x57, 0x1C); sk = L("jd"); a.jmp(sk, cc="C"); b1(a, 0x4F, 0x56); a.label(sk)
    for k, o in enumerate(offs8): a.movrr0(0x1C, 0x48 + k); a.st_io(0x1C, 0, o)
    a.jmp(again)                                               # (P may continue into another)
    a.label(fail)
    a.label(ni)
    ld8(a, 0x5C, JI); ld_ptr(a, 0x56, JS); a.movrr0(0x39, 0x56); b1(a, 0x79, 0x57)   # (I1, the count back)
    a.label(nx)
    a.sb(0x5C, 1); a.jmp(oi, cc="NZ")
    a.label(clr)                                               # LOAT back to 0 (from the first columns kept in JL)
    ld8(a, 0x5C, JN); a.an(0x5C, 0xFF); a.jmp(rt, cc="NZ", neg=True)
    a.ldw(1, JL); lp = L("jq"); a.label(lp)
    a.ldm(0x48, 0x4B, ireg=1, bank1=True)
    a.movrr0(0x38, 0x4A); a.ad(0x38, LOAT & 0xFF); a.ld(0x78, LOAT >> 8); a.ld0(0x1C, 0); a.st_io(0x1C, 0, 0)
    a.sb(0x5C, 1); a.jmp(lp, cc="NZ")
    a.label(rt); a.rtn()


CODE5, CODE6 = 0xBEA0, 0xBB00
SEGS = [(CODE, 0x4000), (CODE2, 0xB120), (CODE3, 0xBA00), (CODE4, 0x9FD0), (CODE5, 0xC000), (CODE6, 0xBC00)]   # code segments: origin, end


# RAM scalars accessed only at their constant addresses (no computed pointer reaches them), hottest first: nmopt may
# keep them in registers nothing else uses
PROMOTE = (CAMK, SP_K1, PCA, SP_FF, SP_FT, SPCNT, PCB, SHI, NLN, SMODE, SP_CB, SP_K0)


def code_blobs(a):
    """Every code segment, labels resolved across them: [(origin, bytes)]."""
    segs = [a] + a.more
    spec = os.environ.get("NMOPT", "all")                  # tools/nmopt.py, the whole-program optimiser: NMOPT=off
    if spec not in ("off", "0", "none", ""):                 # skips it, a list (bounce-test,ldw,...) picks passes
        import nmopt
        ps = ("promote",) + nmopt.PASSES if spec == "all" else tuple(p for p in spec.split(",") if p)
        a.nmopt_stats = nmopt.optimize(segs, a.labels["FRAME"], passes=ps, promote=PROMOTE if "promote" in ps else ())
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
    (emit_log_fold(a) if LOGFOLD else N.emit_log(a, l8=L8F)); N.emit_exp(a, full=True); emit_mul(a)
    emit_frame(a)
    emit_vert(a)
    emit_cterm(hi)
    emit_clear_vcache(a)
    emit_logpos(a)
    emit_proj_x(a)
    emit_proj_y(a)
    emit_side(a)
    emit_rt(a)
    emit_draw_side(hi)
    emit_nclip(hi3)
    emit_guard(hi3)
    emit_sdvx(hi3)
    emit_sdrest(hi5)
    emit_creases(hi6, hi, lo4)
    emit_finish(a)
    emit_corner(hi)
    emit_corner_geo(a)
    emit_frame_start(a)
    emit_walk(lo4, a)
    emit_edges(hi, hi, a, lo4)
    emit_depth(a)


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
        emit_qsq_init(a)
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
            emit_qsq_init(a)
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
    emit_qsq_init(a)                                     # once, at start-up (not part of a frame)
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


WPOSE, WZONE = 0xAC40, 0x8542              # build_walk: a chunk's poses (8 bytes each, to $B11F), every pose's zone
WPP, WZP, WCN = 0x40F8, 0x40FA, 0x40FC     # (RAM) the next pose, the next zone, poses left


def build_walk(poses, name="rom-fzwalk"):
    """A ROM that renders the poses in turn ([px, py, a, z0, E] each), as build_frame does each: for recording
    at the emulator's own speed (fxbench's record). At most (WEND - WPOSE) / 8 poses; then it halts at B."""
    assert len(poses) <= (0xB120 - WPOSE) // 8 and len(poses) <= 0x8800 - WZONE and len(poses) < 256
    chunks, fmt, zb, offs, outside = build_data()
    a = Asm(CODE); a.pst("IE", 0)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    emit_qsq_init(a)
    a.ld(0x40, WPOSE & 0xFF); a.ld(0x41, WPOSE >> 8); a.ld(0x42, WZONE & 0xFF); a.ld(0x43, WZONE >> 8)
    a.ld(0x44, len(poses)); a.ldw(0, WPP - 1); a.stm(0x40, 0x44, ireg=0, bank1=True)
    a.label("A")
    a.label("wk_l")
    ld_ptr(a, 0x48, WPP); set_ireg(a, 2, 0x48, 0x49); a.ldm(PX, 0x37, ireg=2, bank1=False)
    a.movrr(0x48, 0x3A); b1(a, 0x49, 0x7A); st_ptr(a, 0x48, WPP)          # (IZ past it)
    a.label("wk_s"); a.cal("FRAME"); a.cal("CLR_VC"); a.cal("FSTART")
    ld_ptr(a, 0x48, WZP); set_ireg(a, 0, 0x48, 0x49); a.ldm(0x40, 0x40, ireg=0, bank1=True)   # its zone
    a.movrr(0x48, 0x38); b1(a, 0x49, 0x78); st_ptr(a, 0x48, WZP)
    st8(a, 0x40, ZCAM)
    a.cal("WALK"); a.cal("FINISH")
    ld8(a, 0x56, WCN); a.sb(0x56, 1); st8(a, 0x56, WCN); a.jmp("wk_l", cc="NZ")
    a.label("B"); a.jmp("B")
    emit_subs(a)
    blobs = code_blobs(a)
    assert all(o + len(b) <= WZONE or o >= WZONE + len(poses) for o, b in blobs)
    assert all(o + len(b) <= WPOSE or o >= WPOSE + 8 * len(poses) for o, b in blobs)
    data = [(WPOSE, pose_bytes([(p[0], p[1], p[2], p[4]) for p in poses])), (WZONE, bytes(int(p[3]) & 0xFF for p in poses))]
    dst = N.make_rom(blobs + data + chunks + rom_tables(a.labels) + tog_tables(), name)
    return dst, a.labels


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
