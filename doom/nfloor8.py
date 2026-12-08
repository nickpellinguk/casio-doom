#!/usr/bin/env python3
"""Native floor for 16 (or 8) view directions (oct.py's design): the game's floor. Block at native.FLOOR.

Square floor tiles drawn as one-pixel grid lines, rows 40..61 (bands 5..7). In the rotated frame
(u, v) of the view (a quarter turn per two directions), each band of 8 rows is a function of one
sub-tile phase (the top 4 bits of a position's fraction), so it is stored ready-made, in LCD byte
order and inverted (0 = line), 95 columns:
  odd k (45 deg): band = A[iu] AND mirror(A[iv])        (the two diagonal families mirror each other)
  even k (0 deg): band = T0[iv] (iv < 8) or mirror(T0[15 - iv]), AND CR[iu] (rows crossed by a line
                  across the view: whole rows)
Per frame and band, pass 1 builds the band in RAM (P1 forward AND P2 backward AND C, a byte a
column); pass 2 masks it below the walls (NAT[wall bottom]) and ANDs it into the bitmap.
spec() is the exact integer model the native code is checked against.
"""
import math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import native as N
from asm import Asm, CMD
from mac import *
import zfix as M, oct as O

BANDS = (5, 6)                                     # (band 7 is the panel)
Y0, Y1 = 40, 61                                    # rows with lines (y + 1 <= 62 is sampled)
PH = 16                                            # phase index (native: 4 bits)
PQ = 8                                             # distinct phases: index i -> centre (i >> 1 + 0.5) / 8; odd i share


def rep(i): return i - i % (PH // PQ)              # the phase index holding the shared records


def phv(i): return ((i * PQ // PH) + 0.5) / PQ
PATTERN = os.environ.get("FLOOR", "chequer")       # "chequer" (XOR fills: the game's) or "lines" (grid lines, AND)
CHQ = PATTERN == "chequer"
SCALE = 1 if os.environ.get("TILE") == "full" else 2   # tiles per map cell, across (default: half-cell tiles)
SH = {1: 4, 2: 3}[SCALE]
DIRS = int(os.environ.get("DIRS", N.VIEWS))       # view directions: 16 (the game's) or 8
NS = DIRS // 4                                    # sub-directions per quarter turn
SB = NS.bit_length() - 1                          # k >> SB = quarter turn, k & (NS - 1) = sub-direction


def theta(s): return s * math.pi / 2 / NS                          # phase = (position fraction * SCALE) >> 4
FB = {5: 0x5A08, 6: 0x5A88, 7: 0x5B08}            # RAM: band buffers, column x at +1 + x (pieces spill -7..101)
REV = 0x5B80                                      # RAM: the backward source, reversed
SPR = os.environ.get("SPRITE", "1") == "1"         # bands built from line pieces (nsprite.py, nchq.py)
RECN = 5 if CHQ else 4                            # record: piece lo, hi, column, blocks (+ chequer: tail blocks)
SPRA = N.SPRA                                     # the piece routines SF / SX / SL / SR
KV, WMAX = N.KVIEW, N.WMAX
IU, IV, OFF, TMP, CC = 0x13, 0x14, 0x10, 0x08, 0x20  # bank 0


def natab(b):                                      # band b, wall bottom wb 32..63: rows y < wb, LCD bits
    return bytes(M.lcd_bits(sum(1 << r for r in range(8) if 8 * b + r < wb)) for wb in range(32, 64))


def regions():
    """Free ROM for the tables in the game build (measured: the game's blobs without the floor's;
    not $8C20.. after the demo script, which grows with the tour)."""
    return [(0x1100, 0x1760), (0x8100, 0x8108), (0x81FC, 0x8400), (0x88F4, 0x8900), (0x89F4, 0x8A00),
            (0x8D80, 0x8E00), (0x8E90, 0x8F00), (0x93A0, 0x9C00), (0x9CF4, 0x9D00), (0x9DF4, 0x9E00),
            (0xA000, 0xA070), (0xA0A0, 0xAA40), (0xB0D0, 0xB120), (0xB960, 0xBA00), (0xBB00, 0xBC00),
            (0xBD10, 0xC000)]


def inv(rows): return ~M.lcd_bits(rows) & 0xFF


def band_bytes(b, fn):
    """fn(y) -> bit mask over columns 0..94 for row y; -> 95 inverted LCD bytes."""
    rows = {y: fn(y) for y in range(8 * b, 8 * b + 8) if Y0 <= y <= Y1}
    return bytes(inv(sum(1 << (y - 8 * b) for y in rows if rows[y] >> x & 1)) for x in range(95))


def fill_bytes(b, fn):
    """fn(y, x) -> 1 for black; rows Y0..Y1 only -> 95 LCD bytes (1 = black, not inverted)."""
    rows = [y for y in range(8 * b, 8 * b + 8) if Y0 <= y <= Y1]
    return bytes(M.lcd_bits(sum(1 << (y - 8 * b) for y in rows if fn(y, x))) for x in range(95))


def par(v): return math.floor(v) & 1


def build_tables():
    if CHQ: return build_chequer()
    S2 = O.S2; T = {}
    for b in BANDS:
        for i in range(PH):
            ph = phv(i)
            for sd in range(1, NS):                 # X(theta): lines x = const, view at theta
                cs, sn = math.cos(theta(sd)), math.sin(theta(sd))
                T["X", sd, b, i] = band_bytes(b, lambda y: O.crossings(y, ph + O.depth(y) * cs, -sn, cs))
            if i < 8: T["T0", b, i] = band_bytes(b, lambda y: O.crossings(y, ph, 1.0, 0.0))
        T["CR", b] = bytes(inv(sum(1 << (y - 8 * b) for y in range(8 * b, 8 * b + 8) if Y0 <= y <= Y1
                                   and math.floor(phv(i) + O.depth(y)) != math.floor(phv(i) + O.depth(y + 1))))
                           for i in range(PH))
        T["NAT", b] = natab(b)
    T["ONES"] = bytes([0xFF] * 95)
    return T


def build_chequer():
    """Chequerboard: black where floor(U) + floor(V) is odd = stripes(U) XOR stripes(V)."""
    S2 = O.S2; T = {}; C = O.C
    for b in BANDS:
        for i in range(PH):
            ph = phv(i)
            for sd in range(1, NS):
                cs, sn = math.cos(theta(sd)), math.sin(theta(sd))
                T["X", sd, b, i] = fill_bytes(b, lambda y, x: par(ph + SCALE * O.depth(y) * (cs - sn * C[x])))
            if i < 8: T["T0", b, i] = fill_bytes(b, lambda y, x: par(ph + SCALE * O.depth(y) * C[x]))
        T["CR", b] = bytes(M.lcd_bits(sum(1 << (y - 8 * b) for y in range(8 * b, 8 * b + 8) if Y0 <= y <= Y1
                                          and par(phv(i) + SCALE * O.depth(y)))) for i in range(PH))
        T["VR", b] = M.lcd_bits(sum(1 << (y - 8 * b) for y in range(8 * b, 8 * b + 8) if Y0 <= y <= Y1))
        T["NAT", b] = natab(b)
    T["ONES"] = bytes(95)                           # (the neutral source: zero for XOR)
    return T


def phases(px, py, k):
    """(iu, iv) from 8.8 positions: the quarter turn q = k >> SB maps (x, y) -> (y, -x)."""
    ix, iy = ((px * SCALE) & 0xFF) >> 4, ((py * SCALE) & 0xFF) >> 4
    q = k >> SB
    u, v = (ix, iy) if q % 2 == 0 else (iy, ix)
    if q in (2, 3): u ^= 15
    if q in (1, 2): v ^= 15
    return u, v


def sources(T, b, k, iu, iv):
    sd = k & (NS - 1)                               # lines y = const at theta = mirror of X(90 - theta)
    if sd: return T["X", sd, b, iu], T["X", NS - sd, b, iv], (0 if CHQ else 0xFF)
    p1, p2 = (T["T0", b, iv], T["ONES"]) if iv < 8 else (T["ONES"], T["T0", b, 15 - iv])
    return p1, p2, T["CR", b][iu]


def spec(T, px, py, k, wb, screen):
    """screen: {band: bytearray(97)} (column x at 1 + x) -> updated in place."""
    iu, iv = phases(px, py, k)
    for b in BANDS:
        p1, p2, c = sources(T, b, k, iu, iv)
        if CHQ:
            if ((px * SCALE >> 8) + (py * SCALE >> 8)) & 1: c ^= T["VR", b]   # parity of the whole tiles
            f = [~(p1[x] ^ p2[94 - x] ^ c) & 0xFF for x in range(95)] + [0xFF]
        else: f = [p1[x] & p2[94 - x] & c for x in range(95)] + [0xFF]
        for x in range(96):
            screen[b][1 + x] &= f[x] | T["NAT", b][wb[x] - 32]


# ---------------------------------------------------------------- ROM placement
def pack(pieces):
    """Overlap the pieces (a piece may start anywhere): drop those inside another, then merge greedily
    by the longest suffix/prefix overlap. -> (strings, piece -> (string, offset))."""
    if os.environ.get("NOPACK"): return list(pieces), [(p, 0) for p in range(len(pieces))]
    uniq = sorted(set(pieces), key=len, reverse=True); s = []
    for p in uniq:
        if not any(p in q for q in s): s.append(p)
    def ov(a, b):
        for k in range(min(len(a), len(b)) - 1, 0, -1):
            if a[-k:] == b[:k]: return k
        return 0
    while True:
        k, i, j = max(((ov(a, b), i, j) for i, a in enumerate(s) for j, b in enumerate(s) if i != j), default=(0, 0, 0))
        if k < 2: break
        m = s[i] + s[j][k:]; s = [x for t, x in enumerate(s) if t not in (i, j)] + [m]
    return s, [next((j, q.find(p)) for j, q in enumerate(s) if p in q) for p in pieces]


def layout():
    """First fit, largest first, into the old floor's free regions."""
    T = build_tables()
    items = [(key, v) for key, v in T.items() if key[0] != "VR" and not (SPR and (key == "ONES" or key[0] in ("T0", "X")))]
    if SPR:
        pieces, index, bases = spr_data()
        packs, pcoff = pack(pieces)
        for j, v in enumerate(packs): items.append((("PS", j), v))
        for sd in range(NS):
            for b in BANDS:
                for i in (range(8) if sd == 0 else range(PH)):
                    if rep(i) != i: continue
                    items.append((("RL", sd, b, i), bytes(1 + RECN * len(index[sd, b, i]))))
                items.append((("LL", sd, b), bytes(48 if CHQ else 32)))     # (placeholders)
        if CHQ:                                     # run fix-up masks per band: 0 x 8, VR x 8, 0 x 8
            T["MK"] = b"".join(bytes(8) + bytes([T["VR", b]] * 8) + bytes(8) for b in BANDS)
            items.append((("MK"), T["MK"]))
    for b in BANDS:
        if not SPR:
            for name in ("E1", "E2"): items.append(((name, b), bytes(32)))   # placeholders
            for sd in range(1, NS): items += [(("XL", sd, b), bytes(32)), (("XL2", sd, b), bytes(32))]
    if os.environ.get("ROM") == "all":                # standalone tests: the whole freed window
        from extrom import high_free
        free = [list(r) for r in high_free()] + [[0x0000, 0x1800], [0x2000, 0x3000]]
    else: free = [list(r) for r in regions()]
    where = {}
    for key, v in sorted(items, key=lambda kv: -len(kv[1])):
        for f in free:
            a = f[0]
            if key == "MK" and (a & 0xFF) + len(v) > 256: a = (a | 0xFF) + 1     # (one page: no carry)
            if a + len(v) <= f[1]:
                if a > f[0]: free.append([f[0], a])
                where[key] = a; f[0] = a + len(v); break
        else: raise AssertionError(f"no room for {key}")
    def addr_list(adrs): return bytes(a & 0xFF for a in adrs) + bytes(a >> 8 for a in adrs)
    for b in BANDS if not SPR else ():
        for sd in range(1, NS):
            T["XL", sd, b] = addr_list([where["X", sd, b, i] for i in range(PH)])
            T["XL2", sd, b] = addr_list([94 + where["X", sd, b, i] for i in range(PH)])   # (read backward)
        T["E1", b] = addr_list([where["T0", b, i] if i < 8 else where["ONES"] for i in range(PH)])
        T["E2", b] = addr_list([94 + (where["ONES"] if i < 8 else where["T0", b, 15 - i]) for i in range(PH)])
    if SPR:                                         # a phase's record list: count, then (piece lo, hi, column, blocks)
        for (sd, b, i), l in index.items():
            if rep(i) != i: continue
            r = bytearray([len(l)])
            for p, x0, nt in l:
                j, o = pcoff[p]; a_ = where["PS", j] + o; r += bytes([a_ & 0xFF, a_ >> 8, x0, len(pieces[p]) // 8] + ([nt] if CHQ else []))
            T["RL", sd, b, i] = bytes(r)
        for sd in range(NS):
            for b in BANDS:                         # (straight on, phases 8..15: 15 - i, mirrored)
                ph = [i if (sd or i < 8) else 15 - i for i in range(PH)]
                T["LL", sd, b] = addr_list([where["RL", sd, b, rep(i)] for i in ph]) + \
                                 (bytes(bases[sd, b, i] for i in ph) if CHQ else b"")
        T.update({k: v for k, v in items if k[0] == "PS"})
    if "MK" in where: assert (where["MK"] & 0xFF) + len(T["MK"]) <= 256, "masks cross a page"
    blobs = [(where[key], T[key]) for key in where]
    global T_VR
    T_VR = {b: T.get(("VR", b), 0) for b in BANDS}
    return T, where, blobs


# ---------------------------------------------------------------- native code
def idx(a, src, dst):                               # bank-0 dst <- (bank-0 src) >> 4
    a.movrr(0x57, src)
    if SH == 4: a.swp(0x57)
    else:
        for _ in range(SH): a.rod(0x57)
    a.an(0x57, 0x0F); a.movrr0(dst, 0x57)


def set_ireg(a, n, lo, hi):                         # I<n> <- bank-1 hi:lo
    a.movrr0(0x38 + n, lo); a.movrr0(0x1D, hi); a.movrr(0x78 + n, 0x1D)


def fetch_addr(a, lst, ireg_n, ix):                 # I<ireg_n> <- list[ix] (lo, hi halves)
    a.ldw(0, lst); a.ld_ro(0x4A, ix); a.ldw(0, lst + 16); a.ld_ro(0x4B, ix)
    set_ireg(a, ireg_n, 0x4A, 0x4B)


def spr_data():
    """pieces (as stored: padded to 8-byte blocks), index[(sd, b, i)] = [(piece, column, tail blocks)],
    bases[(sd, b, i)] (chequer: the list's parity byte)."""
    if not CHQ:                                     # lines: inverted (AND), padded with $FF, no tails
        import nsprite as NP
        pcs, ix = NP.build()
        return ([bytes(~x & 0xFF for x in v) + bytes([0xFF] * (-len(v) % 8)) for v in pcs],
                {k: [(p, x0, 0) for p, x0 in l] for k, l in ix.items()}, {})
    import nchq as Q
    pcs, pid, ix, bases = [], {}, {}, {}
    for sd in range(NS):
        for b in BANDS:
            for i in (range(8) if sd == 0 else range(PH)):
                if rep(i) != i: bases[sd, b, i] = bases[sd, b, rep(i)]; ix[sd, b, i] = ix[sd, b, rep(i)]; continue
                base, recs = Q.decompose(sd, b, phv(i)); bases[sd, b, i] = base; l = []
                for x0, pc, k, o in Q.runs(recs):              # tail byte: run blocks | overshoot << 4
                    if pc not in pid: pid[pc] = len(pcs); pcs.append(pc)
                    assert k < 16 and o < 8; l.append((pid[pc], x0, k | o << 4))
                ix[sd, b, i] = l
    return pcs, ix, bases


def emit_spr(a, mk=None):
    """The band at ($4E:$4D) + 1 + x, from line pieces (inverted: AND).
    SF: fill 96 columns with $4C. SL / SR: AND every piece of a record list, forward / mirrored
    (column x <- piece column 94 - x); $42:$41 = the list table, $57 = the phase."""
    a.label("SF")
    a.movrr0(0x1D, 0x4C)
    for r in range(0x50, 0x58): a.movrr(r, 0x1D)
    set_ireg(a, 2, 0x4D, 0x4E)
    for _ in range(12): a.stm(0x50, 0x57, ireg=2)
    if CHQ:
        for r in range(8): a.movrr0(0x08 + r, 0x4F)                    # VR -> bank 0 $08-$0F (the tails)
    a.rtn()
    if CHQ:
        a.label("SP")                                                    # $4C = ~($4C ^ (VR if odd tile parity))
        nf = L("sp_n"); a.movrr(0x57, 0x15); a.an(0x57, 1); a.jmp(nf, cc="NZ", neg=True)
        a.movrr0(0x1D, 0x4F); a.xorrr(0x4C, 0x1D)
        a.label(nf); a.xr(0x4C, 0xFF); a.rtn()
        a.label("SX")                                                    # $4C ^= the list's base at the phase
        set_ireg(a, 0, 0x41, 0x42); a.sb(0x57, 256 - 32); a.movrr0(0x18, 0x57); a.ld_ro(0x4A, 0x18)
        a.movrr0(0x1D, 0x4A); a.xorrr(0x4C, 0x1D); a.rtn()
    a.label("SL"); a.ld(0x48, 0); sc = L("sp_c"); a.jmp(sc)
    a.label("SR"); a.ld(0x48, 1)
    a.label(sc)                                                          # ($48: mirrored)
    set_ireg(a, 0, 0x41, 0x42); a.movrr0(0x19, 0x57); a.ld_ro(0x4A, 0x19)
    a.sb(0x57, 256 - 16); a.movrr0(0x18, 0x57); a.ld_ro(0x4B, 0x18)
    set_ireg(a, 0, 0x4A, 0x4B)
    a.ldm(0x40, 0x40, ireg=0)
    dn = L("sp_d"); a.an(0x40, 0xFF); a.jmp(dn, cc="NZ", neg=True)
    rl = L("sp_r"); a.label(rl)
    a.ldm(0x41, 0x40 + RECN, ireg=0)                                     # piece lo, hi, column, blocks (, tails)
    a.movrr(0x46, 0x38); a.movrr0(0x1D, 0x78); a.movrr(0x47, 0x1D)       # (the list pointer)
    set_ireg(a, 0, 0x41, 0x42)
    fw = L("sp_f"); a.an(0x48, 0xFF); a.jmp(fw, cc="NZ", neg=True)
    a.movrr0(0x1D, 0x43); a.ld(0x43, 87); a.subrr(0x43, 0x1D)            # mirrored: first block at 87 - column
    a.label(fw)
    a.movrr0(0x1D, 0x4D); a.addrr(0x43, 0x1D)                           # FB + column (no carry)
    a.movrr0(0x3A, 0x43); a.movrr0(0x39, 0x43); a.ad(0x39, 1)
    a.movrr0(0x1D, 0x4E); a.movrr(0x79, 0x1D); a.movrr(0x7A, 0x1D)
    bl, bf, bs = L("sp_b"), L("sp_bf"), L("sp_bs")                      # (one loop per direction)
    a.an(0x48, 0xFF); a.jmp(bf, cc="NZ", neg=True)
    a.label(bl)                                                          # mirrored: bytes reversed, leftward
    a.ldm(0x50, 0x57, ireg=1); a.ldm(0x00, 0x07, ireg=0, bank1=False)
    for r in range(8): (a.xorrr if CHQ else a.andrr)(0x50 + r, 7 - r)
    a.stm(0x50, 0x57, ireg=2); a.ad(0x39, 256 - 16); a.ad(0x3A, 256 - 16)
    a.sb(0x44, 1); a.jmp(bl, cc="NZ"); a.jmp(bs)
    a.label(bf)                                                          # forward
    a.ldm(0x50, 0x57, ireg=1); a.ldm(0x00, 0x07, ireg=0, bank1=False)
    (a.xrm if CHQ else a.andm)(0x50, 0x00, 8); a.stm(0x50, 0x57, ireg=2)
    a.sb(0x44, 1); a.jmp(bf, cc="NZ")
    a.label(bs)
    if CHQ:                                                              # the run: k blocks of VR, then the
        tn, tl, tf = L("sp_t"), L("sp_l"), L("sp_tf")                    #  o bytes past its end XORed back
        a.movrr0(0x1D, 0x45); a.movrr(0x44, 0x1D); a.an(0x44, 0x0F); a.jmp(tn, cc="NZ", neg=True)
        tr, te = L("sp_tr"), L("sp_te")
        a.an(0x48, 0xFF); a.jmp(tr, cc="NZ")
        a.label(tl)                                                      # forward
        a.ldm(0x50, 0x57, ireg=1); a.xrm(0x50, 0x08, 8); a.stm(0x50, 0x57, ireg=2)
        a.sb(0x44, 1); a.jmp(tl, cc="NZ"); a.jmp(te)
        a.label(tr)                                                      # mirrored: leftward
        a.ldm(0x50, 0x57, ireg=1); a.xrm(0x50, 0x08, 8); a.stm(0x50, 0x57, ireg=2)
        a.ad(0x39, 256 - 16); a.ad(0x3A, 256 - 16)
        a.sb(0x44, 1); a.jmp(tr, cc="NZ")
        a.label(te)
        a.swp(0x45); a.an(0x45, 0x0F)                                    # o; a.jmp(tn, cc="NZ", neg=True)
        mf, mg = L("sp_mf"), L("sp_mg")
        a.an(0x48, 0xFF); a.jmp(mf, cc="NZ", neg=True)
        a.ad(0x39, 8); a.ad(0x3A, 8)                                     # mirrored: the last block is right of here;
        a.movrr0(0x1D, 0x45); a.ld(0x45, 16); a.subrr(0x45, 0x1D); a.jmp(mg)   #  its mask VR on the first o bytes
        a.label(mf); a.ad(0x39, 256 - 8); a.ad(0x3A, 256 - 8)            # forward: VR on the last o bytes
        a.label(mg)
        a.movrr0(0x1D, 0x49); a.addrr(0x45, 0x1D); a.movrr0(0x38, 0x45); a.ld(0x78, mk >> 8)
        a.ldm(0x50, 0x57, ireg=1); a.ldm(0x00, 0x07, ireg=0, bank1=False); a.xrm(0x50, 0x00, 8)
        a.stm(0x50, 0x57, ireg=2)
        a.label(tn)
    a.movrr0(0x38, 0x46); a.movrr0(0x1D, 0x47); a.movrr(0x78, 0x1D)
    a.sb(0x40, 1); a.jmp(rl, cc="NZ")
    a.label(dn); a.rtn()


def spr_block(where):
    sp = Asm(SPRA); emit_spr(sp, where.get("MK")); code = sp.assemble(); assert SPRA + len(code) <= N.FLOOR, len(code)
    return code, sp.labels


def emit_floor(a, where):
    a.label("FLOOR")
    # ---- phases: px, py fractions -> u, v by quarter turn
    idx(a, N.PX, 0x16); idx(a, N.PY, 0x17)
    a.movrr(0x57, 0x16); a.movrr0(IU, 0x57); a.movrr(0x57, 0x17); a.movrr0(IV, 0x57)   # q even: u = x, v = y
    a.movrr0(0x1D, KV); a.movrr(0x57, 0x1D); a.an(0x57, 1 << SB); s = L("qe"); a.jmp(s, cc="NZ", neg=True)
    a.movrr(0x57, 0x17); a.movrr0(IU, 0x57); a.movrr(0x57, 0x16); a.movrr0(IV, 0x57)   # q odd: swapped
    a.label(s)
    a.movrr0(0x1D, KV); a.movrr(0x57, 0x1D); a.an(0x57, 2 << SB); s = L("nu"); a.jmp(s, cc="NZ", neg=True)
    a.movrr(0x57, IU); a.xr(0x57, 15); a.movrr0(IU, 0x57)                              # q 2, 3: -u
    a.label(s)
    a.movrr0(0x1D, KV); a.movrr(0x57, 0x1D); a.an(0x57, 3 << SB); s = L("nv"); a.jmp(s, cc="NZ", neg=True)
    a.xr(0x57, 3 << SB); a.an(0x57, 0xFF); a.jmp(s, cc="NZ", neg=True)                                       # q 1, 2: -v
    a.movrr(0x57, IV); a.xr(0x57, 15); a.movrr0(IV, 0x57)
    a.label(s)
    if CHQ:                                         # bank-0 $15 bit 0: parity of int(px) + int(py)
        if SCALE == 1: a.movrr(0x57, N.PX + 1); a.addrr(0x57, N.PY + 1)
        else:                                                            # bit 7 of each fraction
            a.movrr(0x57, N.PX); a.xorrr(0x57, N.PY); a.an(0x57, 0x80); z = L("pz"); a.jmp(z, cc="NZ", neg=True)
            a.ld(0x57, 1); a.label(z)
        a.movrr0(0x15, 0x57)
    # ---- pass 1: each band into RAM
    for b in BANDS:
        subs, done = [L("sd") for _ in range(NS)], L("go")
        if SPR:                                                           # sd = KV & (NS - 1), counted down
            a.movrr0(0x1D, KV); a.movrr(0x57, 0x1D); a.an(0x57, NS - 1)
            for sd in range(1, NS): a.sb(0x57, 1); a.jmp(subs[sd], cc="NZ", neg=True)
        else:
            for sd in range(1, NS):
                a.movrr0(0x1D, KV); a.movrr(0x57, 0x1D); a.an(0x57, NS - 1); a.xr(0x57, sd); a.an(0x57, 0xFF)
                a.jmp(subs[sd], cc="NZ", neg=True)
        a.ldw(0, where["CR", b]); a.ld_ro(0x4C, IU)                           # (I0 last: the fetches use it)
        nx = L("nx")
        if SPR:
            SP = spr_block(where)[1]
            def lst(sd, ph): a.ld(0x41, where["LL", sd, b] & 0xFF); a.ld(0x42, where["LL", sd, b] >> 8); a.movrr(0x57, ph)
            a.ld(0x4D, FB[b] & 0xFF); a.ld(0x4E, FB[b] >> 8)
            if CHQ: a.ld(0x4F, T_VR[b]); a.ld(0x49, (where["MK"] + 24 * (b - 5)) & 0xFF); a.cal(SP["SP"])
            lst(0, IV)                                                    # (after SP: it uses $57)
            if CHQ: a.cal(SP["SX"])
            a.cal(SP["SF"])
            a.movrr(0x57, IV); rv = L("rv0"); a.an(0x57, 8); a.jmp(rv, cc="NZ")
            a.movrr(0x57, IV); a.cal(SP["SL"]); a.jmp(nx)
            a.label(rv); a.movrr(0x57, IV); a.xr(0x57, 15); a.cal(SP["SR"]); a.jmp(nx)
            for sd in range(1, NS):
                a.label(subs[sd])
                a.ld(0x4C, 0 if CHQ else 0xFF); a.ld(0x4D, FB[b] & 0xFF); a.ld(0x4E, FB[b] >> 8)
                if CHQ:
                    a.ld(0x4F, T_VR[b]); a.ld(0x49, (where["MK"] + 24 * (b - 5)) & 0xFF); a.cal(SP["SP"])
                    lst(sd, IU); a.cal(SP["SX"]); lst(NS - sd, IV); a.cal(SP["SX"])
                a.cal(SP["SF"])
                lst(sd, IU); a.cal(SP["SL"]); lst(NS - sd, IV); a.cal(SP["SR"]); a.jmp(nx)
        else: fetch_addr(a, where["E2", b], 1, IV); fetch_addr(a, where["E1", b], 0, IV); a.jmp(done)
        for sd in range(1, NS) if not SPR else ():
            a.label(subs[sd])
            fetch_addr(a, where["XL2", NS - sd, b], 1, IV); fetch_addr(a, where["XL", sd, b], 0, IU)
            a.ld(0x4C, 0 if CHQ else 0xFF); a.jmp(done)
        if not SPR:
            a.label(done)
            if CHQ:                                                            # C' = ~(C ^ (VR if odd tile parity))
                nf = L("nf"); a.movrr(0x57, 0x15); a.an(0x57, 1); a.jmp(nf, cc="NZ", neg=True)
                a.xr(0x4C, T_VR[b])
                a.label(nf); a.xr(0x4C, 0xFF)
            a.ld(0x4D, FB[b] & 0xFF); a.ld(0x4E, FB[b] >> 8); a.cal("PASS1")
        a.label(nx)
    # ---- pass 2: below the walls, into the bitmap. Per 8 columns, the three bands together: wall
    # bottoms once (bank 0, the lookup offsets), then per band: mask bytes NAT[wb] (bank 1), floor
    # (bank 0) |= masks, bitmap (bank 1) &= that. I0 = the band's NAT, I1 = wall bottoms / floor,
    # I2 = the bitmap (read, stepped back, written). $5E = 1 + 8 block.
    FL = {b: 0x58 + i for i, b in enumerate(BANDS)}                      # bank 1: does a wall reach band b?
    for b in BANDS:
        a.ld(FL[b], 0)
        a.movrr0(0x1D, WMAX); a.ld(0x57, 8 * b); a.subrr(0x57, 0x1D); nw = L("nw"); a.jmp(nw, cc="C", neg=True)
        a.ld(FL[b], 1)
        a.label(nw)
    a.ld(0x5E, 1); a.ld(0x6E, 12)
    bl = L("bl"); a.label(bl)
    a.movrr0(0x39, 0x5E); a.ld(0x79, N.WBA >> 8); a.ldm(0x00, 0x07, ireg=1, bank1=False)   # wall bottoms
    for b in BANDS:
        nat = where["NAT", b] - 32; nn = L("nn")
        fb = FB[b] + 1 - 1                                               # (column x at FB + 1 + x; $5E = 1 + x)
        a.movrr0(0x39, 0x5E); a.ad(0x39, fb & 0xFF); a.ld(0x79, fb >> 8)
        a.ldm(0x08, 0x0F, ireg=1, bank1=False)                           # floor
        a.an(FL[b], 0xFF); a.jmp(nn, cc="NZ", neg=True)
        a.ld0(0x38, nat & 0xFF); a.ld(0x78, nat >> 8)
        for x in range(8): a.ld_ro(0x48 + x, x)
        a.orm0(0x08, 0x48, 8)
        a.label(nn)
        a.movrr0(0x3A, 0x5E); a.ld(0x7A, N.BM + b); a.ldm(0x50, 0x57, ireg=2)   # bitmap
        a.andm(0x50, 0x08, 8)
        a.movrr0(0x3A, 0x5E); a.ad(0x3A, 0xFF); a.stm(0x50, 0x57, ireg=2)
    a.sb(0x5E, 256 - 8); a.sb(0x6E, 1); a.jmp(bl, cc="NZ")
    a.rtn()
    # PASS1: band = P1 (I0, forward) op P2 (I1, backward) op C' ($4C) -> RAM at ($4E:$4D) + 1..
    if True:
        if SPR: return
    a.label("PASS1")
    a.ldw(2, REV); a.ld(0x6E, 5)                                             # P2 backward -> REV + 1..
    lp = L("rv"); a.label(lp)
    for _ in range(19): a.ld_dec(0x48, 1); a.st_inc(0x48, 2)
    a.sb(0x6E, 1); a.jmp(lp, cc="NZ")
    a.ldw(1, REV + 1); set_ireg(a, 2, 0x4D, 0x4E); a.ld(0x6E, 12)
    for r in range(8): a.movrr0(0x08 + r, 0x4C)                                # C in bank 0 $08-$0F
    lp = L("p1"); a.label(lp)
    a.ldm(0x00, 0x07, ireg=0, bank1=False); a.ldm(0x50, 0x57, ireg=1)
    op = a.xrm if CHQ else a.andm
    op(0x50, 0x00, 8); op(0x50, 0x08, 8); a.stm(0x50, 0x57, ireg=2)           # (column 95 comes out unlit:
    a.sb(0x6E, 1); a.jmp(lp, cc="NZ")                                        #  pass 2 ignores it)
    a.rtn()
    return


def emit_block8(a):
    a.label("BLOCK8")
    a.ldm(0x50, 0x57, ireg=0)
    sk = L("nwl"); a.an(0x5A, 0xFF); a.jmp(sk, cc="NZ", neg=True)
    a.movrr(0x59, 0x38); a.movrr(0x58, 0x39); a.movrr0(0x38, 0x58); a.ld(0x78, N.WBA >> 8)
    a.ldm(0x00, 0x07, ireg=0, bank1=False)                              # wall bottoms
    a.movrr0(0x38, 0x5B); a.movrr0(0x1D, 0x5C); a.movrr(0x78, 0x1D)
    for x in range(8): a.ld_ro(0x48 + x, x)
    for x in range(8): a.movrr0(x, 0x48 + x)
    a.orm(0x50, 0x00, 8)
    a.movrr0(0x38, 0x59); a.movrr0(0x1D, 0x5D); a.movrr(0x78, 0x1D)
    a.label(sk)
    a.ldm(0x08, 0x0F, ireg=1, bank1=False); a.andm0(0x08, 0x50, 8); a.stm(0x08, 0x0F, ireg=2, bank1=False)
    a.rtn()


def floor_block():
    T, where, blobs = layout()
    b = Asm(N.FLOOR); emit_floor(b, where); code = b.assemble()
    assert N.FLOOR + len(code) <= N.STRIPS, len(code)
    if SPR: blobs = blobs + [(SPRA, spr_block(where)[0])]
    return code, blobs, T


# ---------------------------------------------------------------- test on the emulator
def test(views, seed=3):
    import random, drawkernel as D
    code, blobs, T = floor_block()
    rnd = random.Random(seed); allok = True
    print(f"floor code {len(code)} bytes, tables {sum(len(v) for _, v in blobs)} bytes")
    for (px, py, k) in views:
        wb = [rnd.choice([32, 32, 40 + rnd.randrange(23), 63]) for _ in range(96)]
        a = Asm(0x1800)
        a.pst("IE", 0); a.pst("IF", 0x01); a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
        a.ldw(2, (N.BM << 8) - 1); a.ld(0x56, 0xFF); a.ld(0x5D, 8)
        a.label("c3"); a.ld(0x5E, 0)
        a.label("c4"); a.st_inc(0x56, 2); a.sb(0x5E, 1); a.jmp("c4", cc="NZ"); a.sb(0x5D, 1); a.jmp("c3", cc="NZ")
        a.ldw(2, N.WBA)                                                   # wall bottoms at WBA + 1 + x
        for x in range(96): a.ld(0x56, wb[x]); a.st_inc(0x56, 2)
        ld16(a, N.PX, px); ld16(a, N.PY, py); a.ld(KV, k); a.ld(WMAX, 63)
        a.label("A"); a.cal(N.FLOOR); a.label("B0")
        N.emit_copy(a)
        a.label("B"); a.jmp("B")
        dst = N.make_rom(blobs + [(N.FLOOR, code), (0x1800, a.assemble())], "rom-floor8")
        lab = dict(a.labels); lab["B"] = lab["B0"]; shot = "/tmp/claude-0/f8.pgm"
        cyc, _ = N.run(dst, lab, shot=shot)
        got = D.read_pgm(shot)
        scr = {b: bytearray([0xFF] * 97) for b in range(8)}
        spec(T, px, py, k, wb, scr)
        want = [[1 if scr[y // 8][1 + x] & M.lcd_bits(1 << (y % 8)) else 0 for x in range(95)] for y in range(63)]
        diff = sum(got[y][x] != want[y][x] for y in range(63) for x in range(95))
        allok &= diff == 0
        print(f"view ({px / 256:.2f}, {py / 256:.2f}, {360 * k / DIRS:.1f} deg): {cyc} cycles, pixel diffs {diff}")
    print("all exact:", allok)
    return allok


if __name__ == "__main__":
    import random as _r; rr = _r.Random(11)
    straight = [(rr.randrange(4096), rr.randrange(4096), NS * rr.randrange(4)) for _ in range(12)]
    test([(512 + 37, 896 + 200, k) for k in range(DIRS)] + [(2176, 640, 1), (1152 + 99, 1664 + 250, DIRS - 2)] + straight)
