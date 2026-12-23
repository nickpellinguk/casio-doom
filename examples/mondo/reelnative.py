"""Mondo Casio reel, natively: the sub-demos of reel.py, run live on the calculator at 130 bpm.

One frame table drives the reel: per frame a renderer, its data, and a delay. The delays are measured on the
emulator (pace) so every frame ends on the 130 bpm schedule: 1/13 s a frame; 3/13 s for the tunnels, which run
at a third of the rate (2 frames a beat, on the pump peaks), since a tunnel frame takes 140-265k cycles.

Renderers
  words    MONDO MONDO CASIO CASIO: beatnative's edge records, XOR-filled (LCD bit order).
  squares  the squares grid, and the four squares side by side then sliding together until nested, XOR-filled:
           per square its corner offsets, angle and centre; its 4 edges walked as edge flags (no clipping
           needed). The grid draws only its first column, then copies those flag columns across (XOR where
           windows would overlap) before the fill, which skips the empty side columns when it can.
  tunnel   the square tunnel: 12 bytes a frame (ring sizes and angles); corners by sine table and shift-add
           multiply, edge slopes from a cotangent table by direction (no division), each edge walked as edge
           flags clipped to the screen (off the left: column 0), then XOR-filled. Point-symmetric, so only the
           left half is walked; the right half goes out as the left turned round (bytes through a REV table).
  cube     one, two, four, four orbiting, then four pumping in turn (solid cubes): per frame precomputed edge records (the outline, plus each edge
           between faces as a pair of toggles w apart, a white seam kept inside the shape), XOR-filled. The
           angle is taken mod 90 (a quarter turn leaves a cube as it was), so the 72 frames share 36 records.

Frame buffer: band b at $4000 + 256b, column x at +8 + x; a column byte holds the band's 8 rows in the LCD's
bit order. Edge flags toggle bits; the fill runs an XOR along each row as the bands go to the LCD.

    python3 examples/mondo/reelnative.py [check] [gif]   pace and build out/rom-mondo-reel; check frames against
                                                         the models; record reelnative.gif from the emulator
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import extrom
from asm import Asm, CMD, DAT
import beat as B, hand, squares, rings

W, H = B.W, B.H
CODE = 0x8000
FB = 0x4000
OFFSETS = [(0,), (0, 32), (0, 22, 43), (0, 16, 32, 48)]          # a polyline's places along its row (px)
ADDR = {}


# ---------------------------------------------------------------- line frames: data and reference

def polys_hand(t):
    """(points, closed, variant) per polyline, in screen pixels: hand.frame's drawing."""
    s = H * (hand.LOW + (hand.HIGH - hand.LOW) * B.heart(t)) / (hand.BOTTOM - hand.TOP)
    cy = H / 2 - s * (hand.TOP + hand.BOTTOM) / 2
    P = lambda x, y: (int(round(W / 2 + s * x)), int(round(cy + s * y)))
    ps, segs = hand.shapes(hand.count(t))
    return [([P(*v) for v in p], True, 0) for p in ps] + [([P(*a), P(*b)], False, 0) for a, b in segs]


def polys_squares(t):
    n = squares.GRIDS[(t // (B.BEAT * 4)) % len(squares.GRIDS)]
    cell = H / n
    a = np.radians(squares.angle(t))
    half = squares.FIT * cell / (2 * (np.cos(np.radians(squares.TURN)) + np.sin(np.radians(squares.TURN))))
    c, s = np.cos(a), np.sin(a)
    corners = [(round(half * (c * x - s * y)), round(half * (s * x + c * y))) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    cxs = [int((W - H) / 2 + cell * (i + 0.5)) for i in range(n)]
    assert tuple(x - cxs[0] for x in cxs) == OFFSETS[n - 1]
    return [([(cxs[0] + x, int(cell * (j + 0.5)) + y) for x, y in corners], True, n - 1) for j in range(n)]


def polys_rings(t):
    a = np.radians(rings.TURN * B.heart(t))
    c, s = np.cos(a), np.sin(a)
    out = []
    for side in rings.SIDES:
        r = side / 2
        out.append(([(W // 2 + round(r * (c * x - s * y)), H // 2 + round(r * (s * x + c * y)))
                     for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], True, 0))
    return out


def ref_lines(polys):
    img = np.zeros((H, W), np.uint8)
    for pts, closed, v in polys:
        for off in OFFSETS[v]:
            q = [(x + off, y) for x, y in pts]
            for k in range(len(q) - (0 if closed else 1)): squares.line(img, *q[k], *q[(k + 1) % len(q)])
    return img


OP_MOVE, OP_VERT, OP_HORZ, OP_END = 0x20, 0x21, 0x22, 0x23


def segments(polys):
    """The polylines as segments (p, q, variant), less any whose pixels the others already cover."""
    sg = []
    for pts, closed, v in polys:
        sg += [(pts[k], pts[(k + 1) % len(pts)], v) for k in range(len(pts) - (0 if closed else 1))]
    full = ref_segs(sg)
    i = 0
    while i < len(sg):
        tr = sg[:i] + sg[i + 1:]
        if (ref_segs(tr) == full).all(): sg = tr
        else: i += 1
    return sg


def ref_segs(sg):
    img = np.zeros((H, W), np.uint8)
    for p, q, v in sg:
        for off in OFFSETS[v]: squares.line(img, p[0] + off, p[1], q[0] + off, q[1])
    return img


def enc_lines(polys):
    """The op stream. General segment: id = variant * 8 + ymajor * 4 + (x falls) * 2 + (y falls), then major,
    minor; it starts where the last one ended. MOVE x + 8, y. VERT x + 8, top, rows. HORZ left + 8, y, count
    (one place only). END."""
    sg = segments(polys)
    for p, q, v in sg:
        for off in OFFSETS[v]: assert all(0 <= x + off < W and 0 <= y < H for x, y in (p, q)), (p, q, off)
    b, pos = bytearray(), None
    left = list(sg)
    while left:
        k = next((i for i, (p, q, v) in enumerate(left) if p == pos), None)      # chain on where we are
        if k is None:
            k = next((i for i, (p, q, v) in enumerate(left) if q == pos), None)
            if k is not None:
                p, q, v = left[k]
                if ref_segs([(q, p, v)]).tolist() == ref_segs([(p, q, v)]).tolist(): left[k] = (q, p, v)
                else: k = None
        if k is None: k = 0
        p, q, v = left.pop(k)
        dx, dy = q[0] - p[0], q[1] - p[1]
        if v == 0 and dx == 0:
            b += bytes([OP_VERT, p[0] + 8, min(p[1], q[1]), abs(dy) + 1]); pos = None; continue
        if v == 0 and dy == 0:
            b += bytes([OP_HORZ, min(p[0], q[0]) + 8, p[1], abs(dx) + 1]); pos = None; continue
        if p != pos: b += bytes([OP_MOVE, p[0] + 8, p[1]])
        ym = abs(dy) > abs(dx)
        b += bytes([v * 8 + ym * 4 + (dx < 0) * 2 + (dy < 0), max(abs(dx), abs(dy)), min(abs(dx), abs(dy))])
        pos = q
    return bytes(b + bytes([OP_END]))


def exec_lines(ops):
    """The op stream, run as the calculator runs it (for checking the encoder)."""
    img = np.zeros((H, W), np.uint8)
    i, x, y = 0, None, None
    while ops[i] != OP_END:
        o = ops[i]
        if o == OP_MOVE: x, y = ops[i + 1] - 8, ops[i + 2]; i += 3; continue
        if o == OP_VERT: img[ops[i + 2]:ops[i + 2] + ops[i + 3], ops[i + 1] - 8] = 1; i += 4; continue
        if o == OP_HORZ: img[ops[i + 2], ops[i + 1] - 8:ops[i + 1] - 8 + ops[i + 3]] = 1; i += 4; continue
        v, ym, fx, fy = o >> 3, (o >> 2) & 1, (o >> 1) & 1, o & 1
        maj, mnr = ops[i + 1], ops[i + 2]; i += 3
        sx, sy = (-1 if fx else 1), (-1 if fy else 1)
        err = ((maj + 1) >> 1) - 1
        for k in range(maj + 1):
            for off in OFFSETS[v]: img[y, x + off] = 1
            if k == maj: break
            if ym: y += sy
            else: x += sx
            err -= mnr
            if err < 0:
                err += maj
                if ym: x += sx
                else: y += sy
    return img


# ---------------------------------------------------------------- native: lines

def emit_lines(a):
    """The op stream at I0 (enc_lines). Position: I2 = band page : column, $7B = the row's bit."""
    a.label("lines")
    a.label("ln_op")
    a.ldm(0x14, 0x16, ireg=0, bank1=False)                          # op, two arguments
    a.movrr(0x51, 0x15); a.sb(0x51, 0xFF)                           # count = major + 1
    a.movrr(0x50, 0x15); a.sb(0x50, 0xFF); a.shr(0x50, 1); a.sb(0x50, 1)    # err = ceil(major / 2) - 1
    a.ldw(1, ADDR["OPL"]); a.ld_ro(0x4E, 0x14, ireg=1); a.movrr0(0x13, 0x4E)
    a.ldw(1, ADDR["OPH"]); a.ld_ro(0x4F, 0x14, ireg=1)
    a.ijmp(0x13, 0x4F)

    def ystep(sy, nxt):
        if not sy: a.shr(0x7B, 1); a.jmp(nxt, cc="NZ"); a.ld(0x7B, 0x80); a.sb(0x7A, 0xFF)
        else: a.shl(0x7B, 1); a.jmp(nxt, cc="NZ"); a.ld(0x7B, 0x01); a.sb(0x7A, 1)
    for v, offs in enumerate(OFFSETS):
        for ym in (0, 1):
            for fx in (0, 1):
                for fy in (0, 1):
                    t = f"lp{v}{ym}{fx}{fy}"
                    xs = 0xFF if fx else 1
                    a.label(t)
                    for off in offs:
                        a.ld_io(0x13, 2, off); a.orm0(0x13, 0x7B, 1); a.st_io(0x13, 2, off)
                    a.sb(0x51, 1); a.jmp("ln_op", cc="NZ", neg=True)
                    if not ym:
                        a.ad(0x3A, xs); a.subrr(0x50, 0x16); a.jmp(t, cc="C", neg=True)
                        a.addrr(0x50, 0x15); ystep(fy, t); a.jmp(t)
                    else:
                        ystep(fy, f"{t}c")
                        a.label(f"{t}c"); a.subrr(0x50, 0x16); a.jmp(t, cc="C", neg=True)
                        a.addrr(0x50, 0x15); a.ad(0x3A, xs); a.jmp(t)

    a.label("ln_move")                                              # MOVE x + 8, y
    a.movrr(0x4C, 0x15); a.movrr0(0x3A, 0x4C)
    a.movrr(0x4C, 0x16); a.biu(0x4C); a.biu(0x4C); a.movrr0(0x12, 0x4C)
    a.ldw(1, ADDR["ROW"]); a.ldm_ro(0x7A, 0x12, 2, ireg=1)
    a.jmp("ln_op")

    # VERT x + 8, top, rows: each band's rows as one mask
    a.label("ln_vert")
    a.movrr(0x4C, 0x15); a.movrr0(0x3A, 0x4C)
    a.movrr(0x4C, 0x16); a.biu(0x4C); a.biu(0x4C); a.movrr0(0x12, 0x4C)
    a.ldw(1, ADDR["ROW"]); a.ldm_ro(0x7A, 0x12, 2, ireg=1)
    a.sb(0x4C, 0xFE); a.movrr0(0x13, 0x4C); a.ld_ro(0x4C, 0x13, ireg=1)   # r = top & 7
    a.ldm(0x51, 0x51, ireg=0)                                       # rows
    a.label("lv_b")
    a.movrr0(0x14, 0x4C); a.ldw(1, ADDR["TOPM"]); a.ld_ro(0x7B, 0x14, ireg=1)
    a.ld(0x4E, 8); a.subrr(0x4E, 0x14); a.movrr0(0x16, 0x4E)        # rows left in the band
    a.movrr0(0x17, 0x51); a.movrr(0x4F, 0x17); a.subrr(0x4F, 0x16)
    a.jmp("lv_l", cc="C"); a.jmp("lv_l", cc="NZ", neg=True)
    a.ld_io(0x13, 2, 0); a.orm0(0x13, 0x7B, 1); a.st_io(0x13, 2, 0)
    a.movrr0(0x17, 0x4F); a.movrr(0x51, 0x17); a.sb(0x7A, 0xFF); a.ld(0x4C, 0); a.jmp("lv_b")
    a.label("lv_l")
    a.addrr(0x4C, 0x17); a.movrr0(0x14, 0x4C); a.ldw(1, ADDR["BOTK"]); a.ld_ro(0x4D, 0x14, ireg=1)
    a.movrr0(0x15, 0x4D); a.andrr(0x7B, 0x15)
    a.ld_io(0x13, 2, 0); a.orm0(0x13, 0x7B, 1); a.st_io(0x13, 2, 0)
    a.jmp("ln_op")

    # HORZ left + 8, y, count: 8 columns at a time
    a.label("ln_horz")
    a.movrr(0x4C, 0x15); a.movrr0(0x3A, 0x4C)
    a.movrr(0x4C, 0x16); a.biu(0x4C); a.biu(0x4C); a.movrr0(0x12, 0x4C)
    a.ldw(1, ADDR["ROW"]); a.ldm_ro(0x7A, 0x12, 2, ireg=1)
    a.ldm(0x51, 0x51, ireg=0)
    a.movrr0(0x10, 0x7B)
    for k in range(8): a.movrr(0x60 + k, 0x10)
    a.label("lh_8")
    a.movrr0(0x17, 0x51); a.movrr(0x4C, 0x17); a.sb(0x4C, 8); a.jmp("lh_2", cc="C")
    a.movrr0(0x17, 0x4C); a.movrr(0x51, 0x17)
    a.ldm_io(0x00, 0x07, 2, 0); a.orm0(0x00, 0x60, 8); a.stm_io(0x00, 0x07, 2, 0); a.adw(2, 8)
    a.jmp("lh_8")
    a.label("lh_2")
    a.an(0x51, 0xFF); a.jmp("ln_op", cc="NZ", neg=True)
    a.label("lh_3")
    a.ld_io(0x13, 2, 0); a.orm0(0x13, 0x7B, 1); a.st_io(0x13, 2, 0); a.ad(0x3A, 1)
    a.sb(0x51, 1); a.jmp("lh_3", cc="NZ")
    a.jmp("ln_op")
    a.label("ln_end"); a.rtn()


def opjt(labels):
    ks = [f"lp{v}{ym}{fx}{fy}" for v in range(4) for ym in (0, 1) for fx in (0, 1) for fy in (0, 1)]
    ks += ["ln_move", "ln_vert", "ln_horz", "ln_end"]
    return bytes(labels[k] & 0xFF for k in ks), bytes(labels[k] >> 8 for k in ks)


def emit_show_plain(a):
    """All 8 bands to the LCD, nibbles swapped (no fill), clearing the buffer behind."""
    a.label("show_plain")
    a.ldm_fill(0x70, 0x77, 0)
    a.ldw(0, FB + 8); a.ldw(2, FB + 7)
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x46, 4)
        a.label(f"sp_b{half}"); a.ld0(0x38, 8); a.ld0(0x3A, 7); a.ld(0x47, 12)
        a.label(f"sp_c{half}")
        a.ldm(0x48, 0x4F, ireg=0); a.swpm(0x48, 0x08, 8)
        a.stlem(0x48, 0x4F, DAT); a.stm(0x70, 0x77, ireg=2)
        a.sb(0x47, 1); a.jmp(f"sp_c{half}", cc="NZ")
        a.sb(0x78, 0xFF); a.sb(0x7A, 0xFF); a.sb(0x46, 1); a.jmp(f"sp_b{half}", cc="NZ")
    a.rtn()


# ---------------------------------------------------------------- the reel

# ---------------------------------------------------------------- tunnels: data, reference

import math
import tunnel as TU
SIN = [round(127 * math.sin(2 * math.pi * i / 256)) for i in range(256)]
COT = [max(-32767, min(32767, round(256 * math.cos(math.pi * i / 256) / math.sin(math.pi * i / 256)))) if i else 32767
       for i in range(256)]                                         # dx per row, 8.8, by direction in 512ths (period 256)
PHI = [round(math.atan2(TU.DEPTH * math.sin(2 * math.pi * d / 256), TU.DEPTH * math.cos(2 * math.pi * d / 256) - 1)
             / (2 * math.pi) * 512) & 255 for d in range(256)]      # radial edge direction against its corner's angle
STEP = {4: 64, 3: 85}
CR = FB + 0x68                                                      # corner records: x, y + 256 (2), angle, ring's PHI


def tun_params(n, t):
    reach = math.sqrt(2) / 2 if n == 4 else 1.0
    k = TU.LOW + (TU.HIGH - TU.LOW) * B.heart(t)
    R = [round(TU.OUTER * reach * k * TU.DEPTH ** j) for j in range(TU.LAYERS + 1)]
    A = [(round(TU.angle(t, j, n) / 360 * 256) + 160) & 255 for j in range(TU.LAYERS + 1)]
    return R, A


def tun_edges(n):
    """[(c, mask, p, q)]: an edge from corner p to corner q (index j*n + i); its direction is 2 * p's angle + c,
    plus p's ring's PHI when mask is $FF (a radial edge). Panels sharing an edge cancel it (XOR)."""
    spans = [STEP[n]] * (n - 1) + [256 - STEP[n] * (n - 1)]
    cnt = {}
    for j in range(TU.LAYERS):
        for s in range(n):
            if (j + s) % 2: continue
            for e in (("S", j, s), ("R", j, (s + 1) % n), ("S", j + 1, s), ("R", j, s)):
                cnt[e] = cnt.get(e, 0) ^ 1
    out = []
    for (kind, j, i), v in cnt.items():
        if not v: continue
        if kind == "S": out.append(((spans[i] + 128) & 255, 0, j * n + i, j * n + (i + 1) % n))
        else: out.append((0, 0xFF, j * n + i, (j + 1) * n + i))
    return out


def mulr(R, c):
    v = (R * abs(c) + 64) >> 7
    return v if c >= 0 else -v


def tun_corners(n, R, A):
    """[(x clamped to a signed byte, y + 256, angle, PHI of the ring's twist)] per corner."""
    out = []
    for j in range(TU.LAYERS + 1):
        ph = PHI[(A[(j + 1) % (TU.LAYERS + 1)] - A[j]) & 255] if j < TU.LAYERS else 0
        th = A[j]
        for i in range(n):
            x = 48 + mulr(R[j], SIN[(th + 64) & 255]); y = 32 + mulr(R[j], SIN[th])
            assert x >= -128
            out.append((min(x, 127), y + 256, th, ph))
            th = (th + STEP[n]) & 255
    return out


def tun_toggles(n, R, A):
    """[(row, column)] the native walker toggles, in order."""
    C = tun_corners(n, R, A); out = []
    for c, mask, p, q in tun_edges(n):
        d = (2 * C[p][2] + c + (C[p][3] & mask)) & 255
        s = COT[d]
        P, Q = C[p], C[q]
        if Q[1] < P[1]: P, Q = Q, P
        if P[1] < 256: ys, kt = 0, 256 - P[1]
        else:
            if P[1] - 256 >= 64: continue
            ys, kt = P[1] - 256, 0
        if Q[1] < 256: continue
        ye, kb = (64, Q[1] - 320) if Q[1] - 256 >= 64 else (Q[1] - 256, 0)
        cnt = ye - ys
        if cnt <= 0: continue
        if s >= 0: x, sw, k, r, dr = P[0] * 256 + 128, s, kt, ys, 1
        else: x, sw, k, r, dr = Q[0] * 256 + 128, -s, kb + 1, ye - 1, -1
        x += sw * k
        if x >= 96 * 256: continue
        while cnt and x < 0:
            out.append((r, 0)); cnt -= 1; r += dr; x += sw
        while cnt and x < 96 * 256:
            out.append((r, x >> 8)); cnt -= 1; r += dr; x += sw
    return out


def walk_edges(C, edges, out):
    """tun_toggles' walk, for corners C and edges [(c, mask, p, q)]."""
    for c, mask, p, q in edges:
        d = (2 * C[p][2] + c + (C[p][3] & mask)) & 255
        s = COT[d]
        P, Q = C[p], C[q]
        if Q[1] < P[1]: P, Q = Q, P
        if P[1] < 256: ys, kt = 0, 256 - P[1]
        else:
            if P[1] - 256 >= 64: continue
            ys, kt = P[1] - 256, 0
        if Q[1] < 256: continue
        ye, kb = (64, Q[1] - 320) if Q[1] - 256 >= 64 else (Q[1] - 256, 0)
        cnt = ye - ys
        if cnt <= 0: continue
        if s >= 0: x, sw, k, r, dr = P[0] * 256 + 128, s, kt, ys, 1
        else: x, sw, k, r, dr = Q[0] * 256 + 128, -s, kb + 1, ye - 1, -1
        x += sw * k
        if x >= 96 * 256: continue
        while cnt and x < 0:
            out.append((r, 0)); cnt -= 1; r += dr; x += sw
        while cnt and x < 96 * 256:
            out.append((r, x >> 8)); cnt -= 1; r += dr; x += sw
    return out


EDGESQ = [(192, 0, i, (i + 1) % 4) for i in range(4)]


def sq_corners(R, A, cx, cy):
    C = []
    th = A
    for i in range(4):
        x = cx + mulr(R, SIN[(th + 64) & 255]); y = cy + mulr(R, SIN[th])
        C.append((min(x, 127), y + 256, th, 0)); th = (th + 64) & 255
    return C


def sq_params(kind, t):
    """(squares [(R, angle, cx, cy)] of the first column, copies (first column, groups, offsets largest first))."""
    if kind == "rings":
        a = (round(rings.TURN * B.heart(t) / 360 * 256) + 160) & 255
        return [(round(sd / 2 * math.sqrt(2)), a, round(cx), 32) for sd, cx in rings.layout(t)], None
    n = squares.GRIDS[(t // (B.BEAT * 4)) % len(squares.GRIDS)]
    cell = H / n
    half = squares.FIT * cell / (2 * (math.cos(math.radians(squares.TURN)) + math.sin(math.radians(squares.TURN))))
    a = (round(squares.angle(t) / 360 * 256) + 160) & 255
    R = round(half * math.sqrt(2))
    cx = int((W - H) / 2 + cell * 0.5)
    sq = [(R, a, cx, int(cell * (j + 0.5))) for j in range(n)]
    if n == 1: return sq, None
    offs = [int((W - H) / 2 + cell * (i + 0.5)) - cx for i in range(1, n)][::-1]
    first, last = sq_span(n)
    G = (last - first + 1) // 8 if (last - first + 1) % 8 == 1 else (last - first + 8) // 8
    return sq, (first, G, offs, int(last == first + 8 * G))         # + one spare column copied on its own


_SPAN = {}


def sq_span(n):
    """The flag columns the grid's first column of squares uses, over its bar."""
    if n not in _SPAN:
        cols = set()
        for t in range(B.BEAT * 4 * squares.GRIDS.index(n), B.BEAT * 4 * (squares.GRIDS.index(n) + 1)):
            sq, _ = sq_params_col(t)
            for q in sq: cols |= {c for r, c in walk_edges(sq_corners(*q), EDGESQ, [])}
        _SPAN[n] = (min(cols), max(cols))
    return _SPAN[n]


def sq_params_col(t):
    n = squares.GRIDS[(t // (B.BEAT * 4)) % len(squares.GRIDS)]
    cell = H / n
    half = squares.FIT * cell / (2 * (math.cos(math.radians(squares.TURN)) + math.sin(math.radians(squares.TURN))))
    a = (round(squares.angle(t) / 360 * 256) + 160) & 255
    R = round(half * math.sqrt(2)); cx = int((W - H) / 2 + cell * 0.5)
    return [(R, a, cx, int(cell * (j + 0.5))) for j in range(n)], n


def walk_edges_sq(sq):
    return [rc for q in sq for rc in walk_edges(sq_corners(*q), EDGESQ, [])]


def sq_toggles_buf(sq, cp):
    tog = np.zeros((H, W + 40), np.uint8)
    for R_, A_, cx, cy in sq:
        assert all(0 <= x < 95 and 256 <= y <= 320 for x, y, _, _ in sq_corners(R_, A_, cx, cy))
        for r, c in walk_edges(sq_corners(R_, A_, cx, cy), EDGESQ, []): tog[r, c] ^= 1
    if cp:
        first, G, offs, extra = cp
        for o in offs:
            if extra: tog[:, first + 8 * G + o] ^= tog[:, first + 8 * G]
            for g in reversed(range(G)):
                c0 = first + 8 * g
                if plain(cp): tog[:, c0 + o:c0 + o + 8] = tog[:, c0:c0 + 8].copy()
                else: tog[:, c0 + o:c0 + o + 8] ^= tog[:, c0:c0 + 8].copy()
    assert not tog[:, W:].any()
    return tog[:, :W]


def ref_squares(kind, t):
    return (np.cumsum(sq_toggles_buf(*sq_params(kind, t)), axis=1) & 1).astype(np.uint8)


def plain(cp):
    first, G, offs, extra = cp
    return not extra and 8 * G <= min([offs[-1]] + [a - b for a, b in zip(offs, offs[1:])])


def enc_squares(sq, cp):
    b = bytes([len(sq)] + [v & 255 for R_, A_, cx, cy in sq
                           for v in (mulr(R_, SIN[(A_ + 64) & 255]), mulr(R_, SIN[A_]), A_, cx, cy)])
    if cp: b += bytes([len(cp[2]) | (0x80 if plain(cp) else 0), cp[0], cp[1] | (0x80 * cp[3])] + cp[2])
    else: b += bytes([0, 0, 0])
    return b


# ---------------------------------------------------------------- cubes

import cube as CU, trail as TR, finale as FI
QH = H // 2


def cube_mask(xy, p):
    """The cube's filled shape a pixel in from its outline (pixels where a white line may go)."""
    from PIL import Image, ImageDraw
    im = Image.new("1", (W, H)); d = ImageDraw.Draw(im)
    for f in CU.FACES:
        a, b, c = p[f[0]], p[f[1]], p[f[2]]
        if np.cross(b - a, c - a)[2] > 0: d.polygon([xy[i] for i in f], fill=1)
    m = np.array(im, bool)
    return m & np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)


def cube_edges(cx, cy, side, m):
    """[(A, B, w)] in screen pixels: the outline of a solid cube's visible faces (w 0), and the edges between
    its faces (w > 0: a white line, as two toggles w columns apart)."""
    p = (CU.CORNERS * side / 2) @ (CU.VIEW @ m).T
    xy = [(cx + x, cy - y) for x, y, _ in p]
    cnt = {}
    for f in CU.FACES:
        a, b, c = p[f[0]], p[f[1]], p[f[2]]
        if np.cross(b - a, c - a)[2] <= 0: continue
        for k in range(4):
            e = tuple(sorted((f[k], f[(k + 1) % 4])))
            cnt[e] = cnt.get(e, 0) + 1
    one = np.zeros((H, W), np.uint8); CU.draw(one, cx, cy, side, m)
    seam = cube_mask(xy, p) & ~one.astype(bool)                     # the model's own white lines
    near = seam | np.roll(seam, 1, 0) | np.roll(seam, -1, 0) | np.roll(seam, 1, 1) | np.roll(seam, -1, 1)
    out = [("mask", cube_mask(xy, p) & near)]                       # where a white line may go
    for (i, j), v in cnt.items():
        A, Bp = xy[i], xy[j]
        if v == 1: out.append((A, Bp, 0))
        else:
            dx, dy = Bp[0] - A[0], Bp[1] - A[1]
            out.append((A, Bp, max(1, int(np.ceil(abs(dx / dy)))) if abs(dy) > 1e-9 else 0))
    return out


def cube_recs(edges):
    """Edge records (row, rows, x 8.8 of the first toggle, slope 8.8, w). An outline edge toggles the rows whose
    centres it crosses; a white line between faces covers, on each row, the run of columns the edge passes
    through within that row's middle (w wide), and stays one pixel inside its ends."""
    recs, mask = [], edges[0][1]
    def keep(r0, n, x, d, w):                                       # trim the line's rows to those inside the shape
        rows = []
        for k in range(n):
            c = (x + k * d) >> 8
            rows.append(0 <= c and c + w <= W and mask[r0 + k, c:c + w].all())
        if w > 1 and n == 1 and not rows[0]:                        # a flat run: trim its columns instead
            cs = [c for c in range(x >> 8, (x >> 8) + w) if 0 <= c < W and mask[r0, c]]
            while cs:                                               # each unbroken stretch of columns
                j = 1
                while j < len(cs) and cs[j] == cs[j - 1] + 1: j += 1
                recs.append((r0, 1, cs[0] << 8, 0, j)); cs = cs[j:]
            return
        k = 0
        while k < n:                                                # each run of good rows becomes a record
            if not rows[k]: k += 1; continue
            j = k
            while j < n and rows[j]: j += 1
            recs.append((r0 + k, j - k, x + k * d, d, w)); k = j
    for A, Bp, w in edges[1:]:
        if A[1] > Bp[1]: A, Bp = Bp, A
        if not w:
            r0, r1 = int(np.ceil(A[1] - 0.5)), int(np.ceil(Bp[1] - 0.5))
            if r1 <= r0: continue
            s = (Bp[0] - A[0]) / (Bp[1] - A[1])
            x = A[0] + (r0 + 0.5 - A[1]) * s + 0.5
            recs.append((r0, r1 - r0, int(round(x * 256)), int(round(s * 256)), 0))
            continue
        dx, dy = Bp[0] - A[0], Bp[1] - A[1]
        L = np.hypot(dx, dy)
        if L < 3: continue
        u = (dx / L, dy / L)                                        # pull the ends in a pixel
        A = (A[0] + u[0], A[1] + u[1]); Bp = (Bp[0] - u[0], Bp[1] - u[1]); dy -= 2 * u[1]; dx -= 2 * u[0]
        r0, r1 = int(np.floor(A[1])), int(np.floor(Bp[1]))
        if r1 == r0 or abs(dy) < 1e-9:                              # flat: one row, its whole run
            xa, xb = sorted((A[0], Bp[0]))
            keep(r0, 1, int(round(xa * 256)), 0, max(1, int(round(xb - xa)) + 1))
            continue
        s = dx / dy
        w = max(1, int(round(abs(s))))
        x = A[0] + (r0 + 0.5 - A[1]) * s - (w - 1) / 2
        keep(r0, r1 - r0 + 1, int(round(x * 256)), int(round(s * 256)), w)
    return recs


def cube_toggles(recs):
    out = []
    for r, n, x, d, w in recs:
        for k in range(n):
            out.append((r + k, x >> 8))
            if w: out.append((r + k, (x >> 8) + w))
            x += d
    return out


def orbit90(a):
    """cube.orbit at an angle taken mod 90 (the four swap places, so the picture is the same)."""
    o = np.radians(a + 45)
    return [(round(W / 2 + CU.ORBIT[0] * np.cos(o + k * np.pi / 2), 6), round(H / 2 + CU.ORBIT[1] * np.sin(o + k * np.pi / 2), 6))
            for k in range(4)]


def cube_frame_edges(t):
    k = CU.LOW + (CU.HIGH - CU.LOW) * B.heart(t)
    a = round(CU.spin(t) % 90, 6)                                  # a quarter turn leaves a cube as it was
    if t < B.BEAT * 4: return [cube_edges(W / 2, H / 2, CU.SIZE * k, CU.rot(1, a))]
    if t < B.BEAT * 8: return [cube_edges(W / 4 + 2, H / 2, CU.SIZE2 * k, CU.rot(1, a)),
                               cube_edges(3 * W / 4 - 2, H / 2, CU.SIZE2 * k, CU.rot(0, a))]
    if t >= B.BEAT * 20: return [cube_edges(cx, cy, side, CU.rot(1, a)) for (cx, cy), side in CU.turns(t)]
    if t >= B.BEAT * 12: return [cube_edges(cx, cy, CU.SIZE4 * k, CU.rot(1, a)) for cx, cy in orbit90(a)]
    return [cube_edges(cx, cy, CU.SIZE4 * k, m) for (cx, cy), m in
            zip(((W / 4, H / 4), (3 * W / 4, H / 4), (W / 4, 3 * H / 4), (3 * W / 4, 3 * H / 4)),
                (CU.rot(1, a), CU.rot(0, a), CU.rot(2, a), CU.rot(1, -a)))]


def cube_frame_recs(t):
    return [r for es in cube_frame_edges(t) for r in cube_recs(es)]


def ref_cube(t):
    tog = np.zeros((H, W + 8), np.uint8)
    for r, c in cube_toggles(cube_frame_recs(t)):
        assert 0 <= r < H and 0 <= c < W, (t, r, c)
        tog[r, c] ^= 1
    return (np.cumsum(tog, axis=1)[:, :W] & 1).astype(np.uint8)


def enc_cube(recs):
    """The outline edges as beatnative's 6-byte records after their count, then the white lines' records (7
    bytes: + w) after theirs. Neither count may be 0 (the walkers run count times, 0 meaning 256)."""
    outl, seams = [r for r in recs if not r[4]], [r for r in recs if r[4]]
    assert outl and seams
    b = bytearray([len(outl)])
    for r, n, x, d, w in outl:
        x += 8 << 8; d &= 0xFFFF
        b += bytes([d & 0xFF, d >> 8, 2 * r, n, x & 0xFF, x >> 8])
    b.append(len(seams))
    for r, n, x, d, w in seams:
        x += 8 << 8; d &= 0xFFFF
        b += bytes([d & 0xFF, d >> 8, 2 * r, n, x & 0xFF, x >> 8, w])
    return bytes(b)


CUBE4_GROUPS = [1, 2, 3, 4, 7, 8, 9, 10]                           # the four corners' 8-column groups


def emit_cube_edges(a):
    """beatnative's edges, with a second toggle w columns on (a white line) when the record's w isn't 0."""
    a.label("cedges")
    a.label("ce_rec")
    a.ldm(0x18, 0x1E, ireg=0, bank1=False)                         # slope, 2 row, rows, x, w
    a.movrr(0x60, 0x1C); a.movrr(0x61, 0x1D); a.movrr(0x52, 0x1B); a.movrr(0x62, 0x1E)
    a.an(0x62, 0xFF); a.jmp("ce_w", cc="NZ")
    a.label("ce_row")
    a.ldm_ro(0x7A, 0x1A, 2, ireg=1)
    a.movrr0(0x3A, 0x61)
    a.ld_io(0x13, 2, 0); a.xrm0(0x13, 0x7B, 1); a.st_io(0x13, 2, 0)
    a.addm(0x60, 0x18, 2); a.ad(0x1A, 2)
    a.sb(0x52, 1); a.jmp("ce_row", cc="NZ")
    a.jmp("ce_nx")
    a.label("ce_w")
    a.ldm_ro(0x7A, 0x1A, 2, ireg=1)
    a.movrr0(0x3A, 0x61)
    a.ld_io(0x13, 2, 0); a.xrm0(0x13, 0x7B, 1); a.st_io(0x13, 2, 0)
    a.addm0(0x3A, 0x62, 1)
    a.ld_io(0x13, 2, 0); a.xrm0(0x13, 0x7B, 1); a.st_io(0x13, 2, 0)
    a.addm(0x60, 0x18, 2); a.ad(0x1A, 2)
    a.sb(0x52, 1); a.jmp("ce_w", cc="NZ")
    a.label("ce_nx")
    a.sb(0x5A, 1); a.jmp("ce_rec", cc="NZ")
    a.rtn()


def band_ptrs(a, g, lo0, lo2):
    """I0 low = lo0 + 8g, I2 low = lo2 + 8g (bank 0 $38, $3A); their highs (the band's page) are left as they are."""
    a.ld0(0x38, lo0 + 8 * g); a.ld0(0x3A, lo2 + 8 * g)


def next_band(a, lab):
    """Both index highs a page on (sb $FF adds 1), and round again while $46 counts down."""
    a.sb(0x78, 0xFF); a.sb(0x7A, 0xFF); a.sb(0x46, 1); a.jmp(lab, cc="NZ")


def emit_show_groups(a, name, groups):
    """show_t, filling only the listed 8-column groups (each run of them holds whole shapes); the rest go out as
    zeros. A loop over each half's 4 bands."""
    a.label(name)
    runs, g = [], 0
    while g < 12:
        k = g
        while k < 12 and (g in groups) == (k in groups): k += 1
        runs.append((g in groups, g, k - g)); g = k
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ldw(0, FB + 1024 * half); a.ldw(2, FB + 1024 * half); a.ld(0x46, 4)
        a.label(f"{name}{half}")
        for fill, g0, n in runs:
            if not fill:
                for _ in range(n): a.stlem(0x70, 0x77, DAT)
                continue
            lab = f"{name}{half}_{g0}"
            band_ptrs(a, g0, 8, 7); a.ld(0x48, 0); a.ld(0x47, n)
            a.label(lab)
            a.ldm(0x10, 0x17, ireg=0, bank1=False)
            a.xrm0(0x10, 0x48, 1)
            for k in range(1, 8):
                a.movrr(0x48 + k, 0x10 + k - 1); a.xrm0(0x10 + k, 0x48 + k, 1)
            a.movrr(0x48, 0x17)
            a.stlem(0x49, 0x4F, DAT); a.stlem(0x48, 0x48, DAT)
            a.stm(0x70, 0x77, ireg=2)
            a.sb(0x47, 1); a.jmp(lab, cc="NZ")
        next_band(a, f"{name}{half}")
    a.rtn()


def ref_tunnel(n, t):
    tog = np.zeros((H, W + 1), np.uint8)
    for r, c in tun_toggles(n, *tun_params(n, t)): tog[r, c] ^= 1
    img = (np.cumsum(tog, axis=1)[:, :W] & 1).astype(np.uint8)
    if n == 4:                                                      # point-symmetric: the right half is the left turned round
        img[:, W // 2:] = img[::-1, W // 2 - 1::-1]
    return img


def emit_tunnel(a):
    """A tunnel frame: data at I0 is R[6], A[6]; bank-1 $57 = n, $53 = -angle step, $5D/$5E = edge table.
    Corners into RAM at CR, then each edge of the table walked into the buffer as edge flags (show_t fills)."""
    def mul(tag):                                                   # bank-0 $20-$22 += bank-1 $68-$6A x $4E
        for b in range(8):
            a.rod(0x4E); a.jmp(f"{tag}{b}", cc="C", neg=True)
            a.addm0(0x20, 0x68, 3)
            a.label(f"{tag}{b}"); a.biu(0x68); a.rou(0x69); a.rou(0x6A)
    a.label("mulr")                                                 # $61,$62 = R ($56) x c ($4F) / 127, rounded, signed
    a.ld0(0x20, 64); a.ld0(0x21, 0); a.ld0(0x22, 0)
    a.movrr0(0x10, 0x56); a.movrr(0x68, 0x10); a.ld(0x69, 0); a.ld(0x6A, 0)
    a.movrr0(0x10, 0x4F); a.movrr(0x4E, 0x10); a.movrr(0x4D, 0x10)
    a.an(0x4D, 0x80); a.jmp("mr_p", cc="NZ", neg=True); a.cmp(0x4E)
    a.label("mr_p")
    mul("mr")
    a.movrr(0x60, 0x20); a.movrr(0x61, 0x21); a.movrr(0x62, 0x22)
    a.biu(0x60); a.rou(0x61); a.rou(0x62)
    a.an(0x4D, 0x80); a.jmp("mr_x", cc="NZ", neg=True); a.cmpm(0x61, 0x62)
    a.label("mr_x"); a.rtn()

    a.label("tc_st")                                                # store a corner: offsets x $61,$62, y $63,$64
    a.addm(0x61, 0x01, 2); a.addm(0x63, 0x33, 2)                    # + centre (48; 32 + 256)
    a.movrr0(0x10, 0x62); a.movrr(0x4F, 0x10); a.xr(0x4F, 0xFF); a.jmp("tc_xs", cc="NZ", neg=True)   # negative: as is
    a.movrr(0x4F, 0x10); a.sb(0x4F, 1); a.jmp("tc_cl", cc="C", neg=True)     # 256 or more: clamp
    a.movrr0(0x10, 0x61); a.movrr(0x4F, 0x10); a.an(0x4F, 0x80); a.jmp("tc_xs", cc="NZ", neg=True)
    a.label("tc_cl"); a.ld(0x61, 127)
    a.label("tc_xs")
    a.movrr0(0x10, 0x61); a.movrr(0x40, 0x10); a.movrr0(0x10, 0x63); a.movrr(0x41, 0x10)
    a.movrr0(0x10, 0x64); a.movrr(0x42, 0x10)
    a.stm(0x40, 0x44, ireg=1)
    a.movrr0(0x10, 0x53); a.subrr(0x43, 0x10)                       # angle += step ($53 holds -step)
    a.rtn()

    a.label("tq4")                                                  # a square's corners: R $56, angle $43
    a.ldw(2, ADDR["SIN"]); a.movrr0(0x36, 0x43); a.ad(0x36, 64); a.ld_ro(0x4F, 0x36, ireg=2)
    a.cal("mulr"); a.movrr0(0x24, 0x61); a.movrr0(0x25, 0x62); a.cmpm(0x61, 0x62); a.movrr0(0x2C, 0x61); a.movrr0(0x2D, 0x62)
    a.ldw(2, ADDR["SIN"]); a.movrr0(0x36, 0x43); a.ld_ro(0x4F, 0x36, ireg=2)
    a.cal("mulr"); a.movrr0(0x26, 0x61); a.movrr0(0x27, 0x62); a.cmpm(0x61, 0x62); a.movrr0(0x2E, 0x61); a.movrr0(0x2F, 0x62)
    a.label("tq4s")                                                 # the corners again, from the same offsets
    for (xl, yl) in ((0x24, 0x26), (0x2E, 0x24), (0x2C, 0x2E), (0x26, 0x2C)):    # (ox, oy) (-oy, ox) (-ox, -oy) (oy, -ox)
        a.movrr(0x61, xl); a.movrr(0x62, xl + 1); a.movrr(0x63, yl); a.movrr(0x64, yl + 1); a.cal("tc_st")
    a.rtn()

    a.label("tun")
    a.ld0(0x01, 48); a.ld0(0x02, 0); a.ld0(0x33, 32); a.ld0(0x34, 1)
    a.ldw(1, CR - 1)
    a.ld0(0x30, 0); a.ld0(0x35, 6); a.ld0(0x37, 7); a.ld(0x55, 6)
    a.label("tc_ring")
    a.ld_ro(0x56, 0x30, ireg=0); a.ld_ro(0x43, 0x35, ireg=0); a.ld_ro(0x44, 0x37, ireg=0)
    a.movrr0(0x36, 0x43); a.subrr(0x44, 0x36)
    a.ldw(2, ADDR["PHI"]); a.movrr0(0x36, 0x44); a.ld_ro(0x44, 0x36, ireg=2)
    a.movrr0(0x10, 0x57); a.movrr(0x54, 0x10)                       # corners to go
    a.sb(0x54, 4); a.jmp("tc_c", cc="NZ")
    a.cal("tq4")
    a.jmp("tc_nr")
    a.label("tc_c")
    a.ld(0x54, 3)
    a.label("tc_c3")
    a.ldw(2, ADDR["SIN"]); a.movrr0(0x36, 0x43); a.ld_ro(0x4F, 0x36, ireg=2)
    a.cal("mulr"); a.movrr0(0x26, 0x61); a.movrr0(0x27, 0x62)
    a.ldw(2, ADDR["SIN"]); a.movrr0(0x36, 0x43); a.ad(0x36, 64); a.ld_ro(0x4F, 0x36, ireg=2)
    a.cal("mulr"); a.movrr(0x63, 0x26); a.movrr(0x64, 0x27); a.cal("tc_st")
    a.sb(0x54, 1); a.jmp("tc_c3", cc="NZ")
    a.label("tc_nr")
    a.ad(0x30, 1); a.ad(0x35, 1); a.ad(0x37, 1)
    a.sb(0x55, 1); a.jmp("tc_ring", cc="NZ")

    a.label("te_walk")                                              # edges of the table at $5D/$5E
    a.movrr0(0x01, 0x5F); a.ld0(0x09, 0x80)                         # $5F: the columns walked (96, or 48: a half)
    a.movrr0(0x38, 0x5D); a.movrr0(0x10, 0x5E); a.movrr(0x78, 0x10)  # I0 = the edge table
    a.ldm(0x53, 0x53, ireg=0)
    a.label("te")
    a.ldm(0x43, 0x46, ireg=0)                                       # c, mask, p, q (RAM low bytes)
    a.ld(0x7A, CR >> 8)
    a.movrr0(0x3A, 0x45); a.ldm(0x10, 0x14, ireg=2, bank1=False)    # P: x, y lo, y hi, angle, PHI (bank 0)
    a.movrr0(0x3A, 0x46); a.ldm(0x48, 0x4A, ireg=2)                 # Q: x, y lo, y hi (bank 1)
    a.biu(0x13); a.andm0(0x14, 0x44, 1); a.addm0(0x13, 0x43, 1)
    a.movrr(0x4B, 0x14); a.addm0(0x13, 0x4B, 1)                     # direction
    a.ldw(2, ADDR["COTL"]); a.ld_ro(0x4C, 0x13, ireg=2)
    a.ldw(2, ADDR["COTH"]); a.ld_ro(0x4D, 0x13, ireg=2)             # s
    a.ld(0x7A, CR >> 8)
    a.tsbm(0x49, 0x11, 2); a.jmp("te_ord", cc="C", neg=True)        # Q above P: swap
    a.movrr0(0x3A, 0x46); a.ldm(0x10, 0x12, ireg=2, bank1=False)
    a.movrr0(0x3A, 0x45); a.ldm(0x48, 0x4A, ireg=2)
    a.label("te_ord")
    a.movrr(0x50, 0x11); a.movrr(0x51, 0x12)
    a.sb(0x51, 1); a.jmp("te_tp", cc="C", neg=True)
    a.movrr0(0x15, 0x50); a.movrr(0x4E, 0x15); a.cmp(0x4E); a.ld(0x50, 0); a.jmp("te_b")   # above: from row 0
    a.label("te_tp")
    a.movrr0(0x15, 0x50); a.movrr(0x4F, 0x15); a.sb(0x4F, 64); a.jmp("te_nx", cc="C", neg=True)
    a.ld(0x4E, 0)
    a.label("te_b")                                                 # $50 = first row, $4E = rows above
    a.sb(0x4A, 1); a.jmp("te_nx", cc="C")
    a.movrr0(0x15, 0x49); a.movrr(0x51, 0x15); a.movrr(0x4F, 0x15); a.sb(0x4F, 64); a.jmp("te_bi", cc="C")
    a.ld(0x51, 64); a.jmp("te_c")                                   # below: $4F = rows below
    a.label("te_bi"); a.ld(0x4F, 0)
    a.label("te_c")                                                 # $51 = end row
    a.movrr0(0x15, 0x51); a.movrr(0x52, 0x15); a.movrr0(0x15, 0x50); a.subrr(0x52, 0x15)
    a.jmp("te_nx", cc="C"); a.jmp("te_nx", cc="NZ", neg=True)       # count
    a.ld(0x79, ADDR["WROWS"] >> 8)
    a.ld0(0x20, 128); a.ld0(0x22, 0)
    a.movrr0(0x15, 0x4D); a.movrr(0x4B, 0x15); a.an(0x4B, 0x80); a.jmp("te_up", cc="NZ")
    # down: from P (bank 0 $10), row $50, $4E rows skipped
    a.movrr(0x4B, 0x10); a.movrr0(0x21, 0x4B)
    a.an(0x4B, 0x80); a.jmp("te_dp", cc="NZ", neg=True); a.ld0(0x22, 0xFF)
    a.label("te_dp")
    a.movrr0(0x39, 0x50); a.biu(0x39)
    a.movrr0(0x10, 0x4C); a.movrr0(0x11, 0x4D)
    a.jmp("te_m")
    a.label("te_up")                                                # up: from Q (bank 1 $48), row $51 - 1
    a.cmpm(0x4C, 0x4D)
    a.movrr0(0x21, 0x48)
    a.movrr(0x4B, 0x21); a.an(0x4B, 0x80); a.jmp("te_uq", cc="NZ", neg=True); a.ld0(0x22, 0xFF)
    a.label("te_uq")
    a.movrr0(0x10, 0x4C); a.movrr0(0x11, 0x4D)
    a.movrr(0x68, 0x10); a.movrr(0x69, 0x11); a.ld(0x6A, 0); a.addm0(0x20, 0x68, 3)   # one row up from the corner
    a.movrr0(0x15, 0x4F); a.movrr(0x4E, 0x15)                       # rows below
    a.movrr0(0x39, 0x51); a.biu(0x39); a.cmp(0x39)
    a.label("te_m")
    a.an(0x4E, 0xFF); a.jmp("te_mx", cc="NZ", neg=True)
    a.movrr(0x68, 0x10); a.movrr(0x69, 0x11); a.ld(0x6A, 0)
    mul("tm")
    a.label("te_mx")
    a.movrr(0x60, 0x20); a.movrr(0x61, 0x21)
    a.movrr(0x4B, 0x22); a.an(0x4B, 0x80); a.jmp("te_neg", cc="NZ")
    a.movrr(0x4B, 0x22); a.sb(0x4B, 1); a.jmp("te_nx", cc="C", neg=True)
    a.tsbm(0x61, 0x01, 1); a.jmp("te_nx", cc="C", neg=True)
    a.label("pm")
    a.ldm(0x7A, 0x7B, ireg=1); a.movrr0(0x3A, 0x61)
    a.ld_io(0x13, 2, 8); a.xrm0(0x13, 0x7B, 1); a.st_io(0x13, 2, 8)
    a.sb(0x52, 1); a.jmp("te_nx", cc="NZ", neg=True)
    a.addm(0x60, 0x10, 2)
    a.tsbm(0x61, 0x01, 1); a.jmp("pm", cc="C")
    a.jmp("te_nx")
    a.label("te_neg")
    a.ld0(0x3A, 0)
    a.label("pl")
    a.ldm(0x7A, 0x7B, ireg=1)
    a.ld_io(0x13, 2, 8); a.xrm0(0x13, 0x7B, 1); a.st_io(0x13, 2, 8)
    a.sb(0x52, 1); a.jmp("te_nx", cc="NZ", neg=True)
    a.addm(0x60, 0x10, 2)
    a.tsbm(0x61, 0x09, 1); a.jmp("pl", cc="C", neg=True)
    a.tsbm(0x61, 0x01, 1); a.jmp("pm", cc="C")
    a.label("te_nx")
    a.sb(0x53, 1); a.jmp("te", cc="NZ")
    a.rtn()


def emit_fast_walk(a):
    """te_walk for the 4 sides of a square wholly on screen (corners at CR): no clipping."""
    a.label("tf_walk")
    a.ldw(0, ADDR["EDGESQ"] + 1); a.ld(0x53, 4); a.ld(0x79, WROWS >> 8)
    a.label("tf")
    a.ldm(0x43, 0x46, ireg=0)
    a.ld(0x7A, CR >> 8)
    a.movrr0(0x3A, 0x45); a.ldm(0x10, 0x14, ireg=2, bank1=False)
    a.movrr0(0x3A, 0x46); a.ldm(0x48, 0x4A, ireg=2)
    a.biu(0x13); a.addm0(0x13, 0x43, 1)                             # direction (no PHI: sides)
    a.ldw(2, ADDR["COTL"]); a.ld_ro(0x4C, 0x13, ireg=2)
    a.ldw(2, ADDR["COTH"]); a.ld_ro(0x4D, 0x13, ireg=2)
    a.ld(0x7A, CR >> 8)
    a.tsbm(0x49, 0x11, 1); a.jmp("tf_ord", cc="C", neg=True)        # Q above P: swap
    a.movrr0(0x3A, 0x46); a.ldm(0x10, 0x12, ireg=2, bank1=False)
    a.movrr0(0x3A, 0x45); a.ldm(0x48, 0x4A, ireg=2)
    a.label("tf_ord")
    a.movrr0(0x15, 0x49); a.movrr(0x52, 0x15); a.subrr(0x52, 0x11); a.jmp("tf_nx", cc="NZ", neg=True)   # rows
    a.ld(0x60, 128)
    a.movrr0(0x15, 0x4D); a.movrr(0x4B, 0x15); a.an(0x4B, 0x80); a.jmp("tf_up", cc="NZ")
    a.movrr(0x61, 0x10); a.movrr(0x4F, 0x11); a.movrr0(0x39, 0x4F); a.biu(0x39)    # down from P
    a.movrr0(0x10, 0x4C); a.movrr0(0x11, 0x4D); a.jmp("tf_l")
    a.label("tf_up")                                                # up from Q, one row above it
    a.cmpm(0x4C, 0x4D)
    a.movrr0(0x14, 0x48); a.movrr(0x61, 0x14)
    a.movrr0(0x10, 0x4C); a.movrr0(0x11, 0x4D); a.addm(0x60, 0x10, 2)
    a.movrr0(0x39, 0x49); a.biu(0x39); a.cmp(0x39)
    a.label("tf_l")
    a.ldm(0x7A, 0x7B, ireg=1); a.movrr0(0x3A, 0x61)
    a.ld_io(0x13, 2, 8); a.xrm0(0x13, 0x7B, 1); a.st_io(0x13, 2, 8)
    a.sb(0x52, 1); a.jmp("tf_nx", cc="NZ", neg=True)
    a.addm(0x60, 0x10, 2); a.jmp("tf_l")
    a.label("tf_nx")
    a.sb(0x53, 1); a.jmp("tf", cc="NZ")
    a.rtn()


def emit_squares(a):
    """XOR-filled squares: data at I0 is m, then per square R, angle, centre x, y; then the copies: k, first
    column, 8-column groups, k column offsets (largest first). Each square's edges walked as edge flags; then the
    flag columns copied (XORed) across: the grid's other columns of squares, drawn once."""
    a.label("sq")
    a.ldm(0x5F, 0x5F, ireg=0)
    a.label("sq_r")
    a.ldm(0x10, 0x14, ireg=0, bank1=False)                          # ox, oy, angle, centre x, y
    a.movrr(0x66, 0x38); a.movrr0(0x15, 0x78); a.movrr(0x67, 0x15)   # keep the data pointer
    a.movrr(0x43, 0x12)
    a.movrr(0x4F, 0x13); a.movrr0(0x01, 0x4F); a.ld0(0x02, 0); a.movrr(0x4F, 0x14); a.movrr0(0x33, 0x4F); a.ld0(0x34, 1)
    a.ld(0x53, -64 & 255); a.ldw(1, CR - 1)
    for src, lo, neg in ((0x10, 0x24, 0x2C), (0x11, 0x26, 0x2E)):  # offsets, sign-extended, and negated
        a.movrr(0x61, src); a.ld(0x62, 0); a.movrr(0x4F, src); a.an(0x4F, 0x80)
        a.jmp(f"sq_s{lo}", cc="NZ", neg=True); a.ld(0x62, 0xFF)
        a.label(f"sq_s{lo}")
        a.movrr0(lo, 0x61); a.movrr0(lo + 1, 0x62); a.cmpm(0x61, 0x62); a.movrr0(neg, 0x61); a.movrr0(neg + 1, 0x62)
    a.cal("tq4s")
    a.label("sq_w")
    a.cal("tf_walk")
    a.movrr0(0x38, 0x66); a.movrr0(0x14, 0x67); a.movrr(0x78, 0x14)
    a.sb(0x5F, 1); a.jmp("sq_r", cc="NZ")
    a.ldm(0x63, 0x65, ireg=0)                                       # k (+$80: plain copies), first column, groups
    a.an(0x63, 0xFF); a.jmp("sq_x", cc="NZ", neg=True)
    a.movrr0(0x14, 0x63); a.movrr(0x62, 0x14); a.an(0x62, 0x80); a.an(0x63, 0x7F)   # $62: plain
    a.movrr0(0x14, 0x65); a.movrr(0x61, 0x14); a.an(0x61, 0x80); a.an(0x65, 0x7F)   # $61: a spare column
    a.sb(0x65, 1)                                                   # groups - 1
    a.movrr0(0x14, 0x65); a.biu(0x14); a.biu(0x14); a.biu(0x14)
    a.movrr(0x4F, 0x14); a.movrr0(0x14, 0x64); a.addrr(0x4F, 0x14)
    a.movrr0(0x15, 0x4F); a.ad(0x15, 8)                             # $15 = the last group's buffer column
    a.label("sq_k")
    a.ldm(0x48, 0x48, ireg=0)                                       # this copy's offset
    a.movrr(0x66, 0x38); a.movrr0(0x14, 0x78); a.movrr(0x67, 0x14)
    a.ld(0x4E, 0x40)                                                # band page
    a.label("sq_b")
    a.movrr0(0x14, 0x4E); a.movrr(0x7A, 0x14); a.movrr(0x79, 0x14); a.movrr(0x78, 0x14)
    a.movrr(0x4D, 0x15); a.movrr0(0x3A, 0x4D)                       # I2: source
    a.movrr0(0x16, 0x48); a.addrr(0x4D, 0x16); a.movrr0(0x39, 0x4D) # I1: target (loads)
    a.sb(0x4D, 1); a.movrr0(0x38, 0x4D)                             # I0: target - 1 (stores)
    a.movrr0(0x16, 0x65); a.movrr(0x4C, 0x16)
    a.an(0x61, 0xFF); a.jmp("sq_e", cc="NZ", neg=True)
    a.ld_io(0x14, 2, 8); a.ld_io(0x13, 1, 8); a.movrr(0x4B, 0x14); a.xrm0(0x13, 0x4B, 1); a.st_io(0x13, 1, 8)
    a.label("sq_e")
    a.an(0x62, 0xFF); a.jmp("sq_p", cc="NZ")
    a.label("sq_g")                                                 # last group first: reads before writes
    a.ldm(0x00, 0x07, ireg=2, bank1=False); a.ldm(0x40, 0x47, ireg=1)
    a.xrm0(0x00, 0x40, 8); a.stm(0x00, 0x07, ireg=0, bank1=False)
    a.sbw(2, 16); a.sbw(1, 16); a.sbw(0, 16)
    a.sb(0x4C, 1); a.jmp("sq_g", cc="C", neg=True)
    a.jmp("sq_nb")
    a.label("sq_p")                                                 # targets empty, windows apart: plain copy
    a.ldm(0x00, 0x07, ireg=2, bank1=False); a.stm(0x00, 0x07, ireg=0, bank1=False)
    a.sbw(2, 16); a.sbw(0, 16)
    a.sb(0x4C, 1); a.jmp("sq_p", cc="C", neg=True)
    a.label("sq_nb")
    a.sb(0x4E, 0xFF)                                                # next band
    a.movrr0(0x14, 0x4E); a.movrr(0x4D, 0x14); a.sb(0x4D, 0x48); a.jmp("sq_b", cc="C")
    a.movrr0(0x38, 0x66); a.movrr0(0x14, 0x67); a.movrr(0x78, 0x14)
    a.sb(0x63, 1); a.jmp("sq_k", cc="NZ")
    a.label("sq_x")
    a.rtn()


def line_frames():
    """(name, frames as polyline lists) for the line parts, in reel order."""
    return [("hand", [polys_hand(t) for t in range(B.BEAT * 4)]),
            ("squares", [polys_squares(t) for t in range(squares.FRAMES)]),
            ("rings", [polys_rings(t) for t in range(B.BEAT * 4 * 2)])]


def enc_recs(recs):
    """Edge records as beatnative's (6 bytes each), after their count."""
    b = bytearray([len(recs)])
    for r, n, x, d in recs:
        x += 8 << 8; d &= 0xFFFF
        b += bytes([d & 0xFF, d >> 8, 2 * r, n, x & 0xFF, x >> 8])
    return bytes(b)


def title_recs():
    recs = []
    for text, dy in (("MONDO", -13), ("CASIO", 13)):
        xs = [x for p in B.word(text) for x, _ in p]
        recs += [(row + dy, n, x, d) for row, n, x, d in B.records(B.W * 0.75 / (max(xs) - min(xs)), text)]
    return recs


FRAME = round(910_000 / B.FPS)                                      # cycles a frame at 13 fps
HOLD = 16                                                           # title: frames per entry (16-bit delays)


def frame_list():
    """[(kind, data bytes, model image, frames it lasts)]: the reel in order. Kind flags: $80 blank the LCD
    first, $40 hold (draw nothing, just wait)."""
    out = []
    for t in range(48):
        out.append((K_WORDS | (0x80 if t == 0 else 0), enc_recs(B.records(B.size(t), B.text(t))), B.frame(t), 1))
    for name, nf in (("squares", squares.FRAMES), ("rings", rings.FRAMES)):
        for t in range(nf):
            sq, cp = sq_params(name, t)
            wide = any(not 16 <= c < 80 for r, c in walk_edges_sq(sq))
            out.append((K_SQW if wide else K_SQ, enc_squares(sq, cp), ref_squares(name, t), 1))
    for n, kind in ((4, K_TUN4),):                    # a third of the rate: t = 1, 4, 7, ... (pump peaks)
        ts = list(range(1, TU.FRAMES, TUN_RATE[n]))
        for k, t in enumerate(ts):
            last = TU.FRAMES if k + 1 == len(ts) else ts[k + 1]
            out.append((kind, bytes(sum(tun_params(n, t), [])), ref_tunnel(n, t), last - (t if k else 0)))           # the first also covers frame 0
    orb = range(B.BEAT * 12, B.BEAT * 20)                                       # the orbit: half rate (4 cubes
    for t in [t for t in range(CU.FRAMES) if t not in orb or t % 2 == 0]:       # over the whole screen)
        c4 = B.BEAT * 8 <= t < B.BEAT * 12 or t >= B.BEAT * 20                  # in the corners: their groups only
        out.append((K_CUBE4 if c4 else K_CUBE, enc_cube(cube_frame_recs(t)), ref_cube(t), 2 if t in orb else 1))
    for t in range(TR.FRAMES):                                       # the trail: a quarter of one of 4 frames
        out.append((K_QUAD, enc_quarter(TR.QUARTERS[TR.offset(t)]), TR.frame(t), 1))
    for t in range(0, FI.FRAMES, 2):                                 # the finale: trail forwards, words over it,
        w = t % (B.BEAT * 4)                                         # at half rate (the copy, words and fill)
        out.append((K_FIN + (t // 2) % 4, enc_recs(B.records(B.size(w), B.text(w))), FI.frame(t), 2))   # shares the opening's
    return out


K_SQW, K_WORDS, K_TITLE, K_TUN4, K_TUN3, K_SQ, K_CUBE, K_CUBE4, K_QUAD, K_FIN = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9      # K_SQW: squares, the whole width filled
TUN_RATE = {4: 3, 3: 3}                                             # frames a tunnel frame lasts (2 a beat)


def emit_show_words(a, name, halves):
    """beatnative's show for the given bands: each 8 columns run through a running XOR (the fill), sent to the
    LCD (its own bit order, no swap) and cleared behind."""
    a.label(name)
    for half, bands in halves:
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, bands[0] & 3); a.stlem(0x40, 0x42, CMD)
        for band in bands:
            a.ldw(0, FB + 8 + 256 * band); a.ldw(2, FB + 7 + 256 * band); a.ld(0x48, 0); a.ld(0x47, 12)
            a.label(f"{name}{band}")
            a.ldm(0x10, 0x17, ireg=0, bank1=False)
            a.xrm0(0x10, 0x48, 1)
            for k in range(1, 8):
                a.movrr(0x48 + k, 0x10 + k - 1); a.xrm0(0x10 + k, 0x48 + k, 1)
            a.movrr(0x48, 0x17)
            a.stlem(0x49, 0x4F, DAT); a.stlem(0x48, 0x48, DAT)
            a.stm(0x70, 0x77, ireg=2)
            a.sb(0x47, 1); a.jmp(f"{name}{band}", cc="NZ")
    a.rtn()


def emit_show_win(a, name, g0, groups):
    """show_t, but only 8-column groups g0 .. g0 + groups - 1 are filled; the rest (never drawn in) go out as zeros."""
    a.label(name)
    for half, bands in ((0, (0, 1, 2, 3)), (1, (4, 5, 6, 7))):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        for band in bands:
            for k in range(g0): a.stlem(0x70, 0x77, DAT)
            a.ldw(0, FB + 8 + 8 * g0 + 256 * band); a.ldw(2, FB + 7 + 8 * g0 + 256 * band); a.ld(0x48, 0); a.ld(0x47, groups)
            a.label(f"{name}{band}")
            a.ldm(0x10, 0x17, ireg=0, bank1=False)
            a.xrm0(0x10, 0x48, 1)
            for k in range(1, 8):
                a.movrr(0x48 + k, 0x10 + k - 1); a.xrm0(0x10 + k, 0x48 + k, 1)
            a.movrr(0x48, 0x17)
            a.stlem(0x49, 0x4F, DAT); a.stlem(0x48, 0x48, DAT)
            a.stm(0x70, 0x77, ireg=2)
            a.sb(0x47, 1); a.jmp(f"{name}{band}", cc="NZ")
            for k in range(12 - g0 - groups): a.stlem(0x70, 0x77, DAT)
    a.rtn()


def rev_table():
    """A column byte with its band's 8 rows upside down (LCD bit order: rows 0-3 bits 3-0, rows 4-7 bits 7-4)."""
    bit = [8, 4, 2, 1, 0x80, 0x40, 0x20, 0x10]
    return bytes(sum(bit[7 - k] for k in range(8) if v & bit[k]) for v in range(256))


def enc_quarter(q):
    """A 48 x 32 quarter as 4 bands of 48 column bytes (LCD bit order)."""
    bit = [8, 4, 2, 1, 0x80, 0x40, 0x20, 0x10]
    return bytes(sum(bit[k] for k in range(8) if q[8 * b + k, x]) for b in range(4) for x in range(48))


def emit_show_quad(a):
    """A frame from the quarter at I0: band b (0-3) is its band b, then the same backwards; band 7-b is that
    upside down (each byte through REV)."""
    def i1_from_i0():                                               # I1 = I0 (lo bank 0 $38/$39, hi bank 1 $78/$79)
        a.movrr(0x50, 0x38); a.movrr0(0x39, 0x50); a.movrr0(0x10, 0x78); a.movrr(0x79, 0x10)
    a.label("show_quad")
    a.ldw(2, ADDR["REV"])
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        if half: a.sbw(0, 48)                                       # bands 4-7: quarter bands 3, 2, 1, 0
        for band in range(4):
            lab = f"sqd{half}{band}"
            a.ld(0x47, 6); a.label(lab + "l")
            if half:
                a.ldm(0x10, 0x17, ireg=0, bank1=False)
                for k in range(8): a.ld_ro(0x48 + k, 0x10 + k, ireg=2)
            else:
                a.ldm(0x48, 0x4F, ireg=0)
            a.stlem(0x48, 0x4F, DAT); a.sb(0x47, 1); a.jmp(lab + "l", cc="NZ")
            i1_from_i0(); a.sbw(1, 8)
            a.ld(0x47, 6); a.label(lab + "r")
            a.ldm(0x10, 0x17, ireg=1, bank1=False); a.sbw(1, 16)
            for k in range(8):
                if half: a.ld_ro(0x48 + k, 0x17 - k, ireg=2)
                else: a.movrr(0x48 + k, 0x17 - k)
            a.stlem(0x48, 0x4F, DAT); a.sb(0x47, 1); a.jmp(lab + "r", cc="NZ")
            if half and band < 3: a.sbw(0, 96)
    a.rtn()


def fin_toggles(q):
    """The top half of a finale trail frame (its quarter mirrored left-right) as edge flags: 4 bands of 96 column
    bytes, a bit set where the row changes colour (LCD bit order). The bottom half is these bands upside down."""
    top = np.hstack([q, q[:, ::-1]])
    d = top ^ np.hstack([np.zeros((QH, 1), np.uint8), top[:, :-1]])
    bit = [8, 4, 2, 1, 0x80, 0x40, 0x20, 0x10]
    return bytes(sum(bit[k] for k in range(8) if d[8 * b + k, x]) for b in range(4) for x in range(W))


def emit_finale(a):
    """The finale: the kind is K_FIN + the trail frame (0-3); data is word records (the opening's). The trail's edge flags are copied into the
    frame buffer (bottom bands through REV), the words' edges toggled on top, and show_t's fill gives the XOR."""
    a.label("k_fin")                                                # $4F: the kind - 9 (the trail frame) + 1
    a.movrr(0x64, 0x38); a.movrr0(0x10, 0x78); a.movrr(0x65, 0x10)  # keep I0 (the word records)
    for i in range(3):
        a.sb(0x4F, 1); a.jmp(f"fq{i}", cc="NZ", neg=True)
    a.ldw(0, ADDR["FQ3"]); a.jmp("fq_go")
    for i in range(3):
        a.label(f"fq{i}"); a.ldw(0, ADDR[f"FQ{i}"]); a.jmp("fq_go")
    a.label("fq_go")
    a.movrr(0x66, 0x38); a.movrr0(0x10, 0x78); a.movrr(0x67, 0x10)  # keep I0 (the trail's edge flags)
    a.ldw(2, FCNT); a.ld_io(0x13, 2, 0)                             # i: the finale's step
    a.ld_io(0x12, 2, 0); a.ad(0x12, 1); a.st_io(0x12, 2, 0)
    a.ldw(2, ADDR["FMK"]); a.ld_ro(0x45, 0x13, ireg=2)              # K: top bands kept whole
    a.ldw(2, ADDR["FMM"]); a.ld_ro(0x50, 0x13, ireg=2)              # band K's rows kept, as a mask
    a.movrr0(0x14, 0x50)
    for k in range(1, 8): a.movrr(0x50 + k, 0x14)                   # in $50-$57 (for andm0)
    a.ldw(1, ADDR["REV"])
    for low in (0, 1):                                              # the top bands, then the bottom (upside down)
        if low: a.movrr0(0x38, 0x66); a.movrr0(0x10, 0x67); a.movrr(0x78, 0x10)
        a.ldw(2, FB + 7 + 256 * 7 * low)
        a.movrr0(0x14, 0x45); a.movrr(0x46, 0x14); a.an(0x46, 0xFF); a.jmp(f"fm_p{low}", cc="NZ", neg=True)
        a.label(f"fm_b{low}"); a.ld0(0x3A, 7); a.ld(0x47, 12)
        a.label(f"fm_c{low}")
        if low:
            a.ldm(0x10, 0x17, ireg=0, bank1=False)
            for k in range(8): a.ld_ro(0x48 + k, 0x10 + k, ireg=1)
        else:
            a.ldm(0x48, 0x4F, ireg=0)
        a.stm(0x48, 0x4F, ireg=2)
        a.sb(0x47, 1); a.jmp(f"fm_c{low}", cc="NZ")
        a.sb(0x7A, 1 if low else 0xFF); a.sb(0x46, 1); a.jmp(f"fm_b{low}", cc="NZ")
        a.label(f"fm_p{low}"); a.ld0(0x3A, 7); a.ld(0x47, 12)          # band K: only its kept rows
        a.label(f"fm_q{low}")
        a.ldm(0x10, 0x17, ireg=0, bank1=False); a.andm0(0x10, 0x50, 8)
        if low:
            for k in range(8): a.ld_ro(0x48 + k, 0x10 + k, ireg=1)
            a.stm(0x48, 0x4F, ireg=2)
        else:
            a.stm(0x10, 0x17, ireg=2, bank1=False)
        a.sb(0x47, 1); a.jmp(f"fm_q{low}", cc="NZ")
    a.movrr0(0x38, 0x64); a.movrr0(0x10, 0x65); a.movrr(0x78, 0x10)  # back to the word records
    a.ldm(0x5A, 0x5A, ireg=0); a.ldw(1, ADDR["WROW"]); a.cal("edges"); a.cal("show_t"); a.jmp("B")


def emit_show_half(a):
    """show for a point-symmetric frame drawn in the left half: fill the left halves in place, then send each
    band's left half, and for its right half the opposite band's left half backwards, rows upside down."""
    a.label("show_h")
    a.ldw(0, FB); a.ldw(2, FB); a.ld(0x46, 8)                       # band 0's page; bands to go
    a.label("hf_b")
    band_ptrs(a, 0, 8, 7)
    a.ld(0x48, 0); a.ld(0x47, 6)
    if True:
        a.label("hf")
        a.ldm(0x10, 0x17, ireg=0, bank1=False)
        a.xrm0(0x10, 0x48, 1)
        for k in range(1, 8):
            a.movrr(0x48 + k, 0x10 + k - 1); a.xrm0(0x10 + k, 0x48 + k, 1)
        a.movrr(0x48, 0x17)
        a.stm(0x10, 0x17, ireg=2, bank1=False)
        a.sb(0x47, 1); a.jmp("hf", cc="NZ")
    next_band(a, "hf_b")
    for half, bands in ((0, (0, 1, 2, 3)), (1, (4, 5, 6, 7))):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        for band in bands:
            a.ldw(0, FB + 8 + 256 * band); a.ld(0x47, 6)
            a.label(f"hl{band}"); a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT); a.sb(0x47, 1); a.jmp(f"hl{band}", cc="NZ")
            a.ldw(1, FB + 8 + 40 + 256 * (7 - band)); a.ldw(2, ADDR["REV"]); a.ld(0x47, 6)
            a.label(f"hr{band}"); a.ldm(0x10, 0x17, ireg=1, bank1=False); a.sbw(1, 16)
            for k in range(8): a.ld_ro(0x48 + k, 0x17 - k, ireg=2)
            a.stlem(0x48, 0x4F, DAT); a.sb(0x47, 1); a.jmp(f"hr{band}", cc="NZ")
    for band in range(8):
        a.ldw(2, FB + 7 + 256 * band)
        for k in range(6): a.stm(0x70, 0x77, ireg=2)
    a.rtn()


def emit(a, nframes, stop):
    import beatnative as BN
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ldm_fill(0x70, 0x77, 0)
    a.ldw(2, FB + 7); a.ld(0x46, 8)                                 # the buffer starts clear
    a.label("in_b"); a.ld0(0x3A, 7); a.ld(0x47, 12)
    a.label("in_c"); a.stm(0x70, 0x77, ireg=2); a.sb(0x47, 1); a.jmp("in_c", cc="NZ")
    a.sb(0x7A, 0xFF); a.sb(0x46, 1); a.jmp("in_b", cc="NZ")
    a.cal("blank")
    a.label("R")
    a.ldw(2, FCNT); a.ld0(0x13, 0); a.st_io(0x13, 2, 0)            # the finale's step counter
    a.ld(0x6C, ADDR["FT"] & 0xFF); a.ld(0x6D, ADDR["FT"] >> 8)      # frame table pointer
    n = stop or nframes
    a.ld(0x6E, n & 0xFF); a.ld(0x6F, (n >> 8) + 1)                  # frames to go (lo, hi + 1)
    a.label("A")
    a.movrr0(0x39, 0x6C); a.movrr0(0x11, 0x6D); a.movrr(0x79, 0x11) # I1 = the entry
    a.ldm(0x58, 0x5C, ireg=1)                                       # kind, data lo/hi, delay lo + 1, hi
    a.movrr0(0x38, 0x59); a.movrr0(0x10, 0x5A); a.movrr(0x78, 0x10) # I0 = the data
    a.movrr0(0x10, 0x58)
    a.movrr(0x4F, 0x10); a.an(0x4F, 0x80); a.jmp("A_nb", cc="NZ", neg=True); a.cal("blank")
    a.label("A_nb")
    a.movrr(0x4F, 0x10); a.an(0x4F, 0x40); a.jmp("B", cc="NZ")
    a.movrr(0x4F, 0x10); a.an(0x4F, 0x3F); a.jmp("k_sqw", cc="NZ", neg=True)
    a.sb(0x4F, 1); a.jmp("k_words", cc="NZ", neg=True)
    a.sb(0x4F, 1); a.jmp("k_title", cc="NZ", neg=True)
    a.sb(0x4F, 1); a.jmp("k_tq", cc="NZ")
    a.ld(0x5F, 48); a.ld(0x57, 4); a.ld(0x53, -64 & 255); a.ld(0x5D, ADDR["EDGES4"] & 0xFF); a.ld(0x5E, ADDR["EDGES4"] >> 8)
    a.cal("tun"); a.cal("show_h"); a.jmp("B")
    a.label("k_tq")
    a.sb(0x4F, 1)                                                   # kind 4 (the triangle tunnel) is gone
    a.sb(0x4F, 1); a.jmp("k_sq5", cc="NZ", neg=True)
    a.sb(0x4F, 1); a.jmp("k_c1", cc="NZ", neg=True)
    a.sb(0x4F, 1); a.jmp("k_c4", cc="NZ", neg=True)
    a.sb(0x4F, 1); a.jmp("k_fin", cc="NZ")
    a.cal("show_quad"); a.jmp("B")                                  # the trail: a stored quarter, mirrored
    emit_finale(a)
    a.label("k_c4"); a.ldm(0x5A, 0x5A, ireg=0); a.ldw(1, ADDR["WROW"]); a.cal("edges"); a.ldm(0x5A, 0x5A, ireg=0); a.cal("cedges"); a.cal("show_c4"); a.jmp("B")
    a.label("k_c1"); a.ldm(0x5A, 0x5A, ireg=0); a.ldw(1, ADDR["WROW"]); a.cal("edges"); a.ldm(0x5A, 0x5A, ireg=0); a.cal("cedges"); a.cal("show_t"); a.jmp("B")
    a.label("k_sq5")
    a.cal("sq"); a.cal("show_q"); a.jmp("B")
    a.label("k_tun"); a.cal("tun")
    a.cal("show_t"); a.jmp("B")
    a.label("k_title")
    a.ldm(0x5A, 0x5A, ireg=0); a.ldw(1, ADDR["WROW"]); a.cal("edges"); a.cal("show_t"); a.jmp("B")
    a.label("k_words")
    a.ldm(0x5A, 0x5A, ireg=0); a.ldw(1, ADDR["WROW"]); a.cal("edges"); a.cal("show_w"); a.jmp("B")
    a.label("k_sqw"); a.cal("sq"); a.cal("show_t")
    a.label("B")
    a.label("dl"); a.sb(0x5B, 1); a.jmp("dl", cc="NZ"); a.sb(0x5C, 1); a.jmp("dl", cc="C", neg=True)
    a.ld0(0x14, 5); a.ld0(0x15, 0); a.addm(0x6C, 0x14, 2)           # next entry
    a.sb(0x6E, 1); a.jmp("A", cc="NZ"); a.sb(0x6F, 1); a.jmp("A", cc="NZ")
    if stop:
        a.label("halt"); a.jmp("halt")
    a.jmp("R")
    a.label("blank"); BN.emit_blank(a); a.rtn()
    BN.emit_edges(a)
    emit_show_words(a, "show_w", ((0, (2, 3)), (1, (4, 5))))
    emit_show_words(a, "show_t", ((0, (0, 1, 2, 3)), (1, (4, 5, 6, 7))))
    emit_show_win(a, "show_q", 2, 8)
    emit_show_half(a)
    emit_show_quad(a)
    emit_show_groups(a, "show_c4", CUBE4_GROUPS); emit_cube_edges(a)
    emit_tunnel(a); emit_squares(a); emit_fast_walk(a)


def tables(frames):
    wrow = [(0x40 + (r >> 3), [8 >> k if k < 4 else 0x80 >> (k - 4) for k in range(8)][r & 7]) for r in range(64)]
    edges = lambda n: bytes([len(tun_edges(n))] + [v for c, m, p, q in tun_edges(n) for v in (c, m, (CR + 5 * p) & 255, (CR + 5 * q) & 255)])
    t = {"SIN": bytes(v & 255 for v in SIN), "COTL": bytes(v & 255 for v in COT), "COTH": bytes((v >> 8) & 255 for v in COT),
         "PHI": bytes(PHI), "REV": rev_table(), **{f"FQ{i}": fin_toggles(FI.QUARTERS[i]) for i in range(4)},
         "FMK": bytes((32 - FI.mask(i)) // 8 for i in range(FI.FRAMES // 2)),
         "FMM": bytes(sum([8, 4, 2, 1, 0x80, 0x40, 0x20, 0x10][k] for k in range((32 - FI.mask(i)) % 8)) for i in range(FI.FRAMES // 2)), "EDGES4": edges(4), "EDGESQ": bytes([4] + [v for c, m, p, q in EDGESQ for v in (c, m, (CR + 5 * p) & 255, (CR + 5 * q) & 255)]),
         }
    return t


FCNT = 0x41F8                                                       # RAM: the finale's step (a spare byte of band 1's page)
WROWS = 0x1000                                                      # page-aligned: rows 0-63 (page, bit), then 63-0


def free_ranges():
    """Blank external ROM, as CPU ranges: the freed $8000-$BFFF window and rom1's empty low 16 KB (less WROWS)."""
    return [list(r) for r in extrom.high_free()] + [[WROWS + 256, 0x4000]]


def place(sizes, start):
    """Addresses for blobs {name: size}: the biggest first, each in the first free range it fits."""
    free = [[max(lo, start) if lo <= start < hi else lo, hi] for lo, hi in free_ranges() if hi > start or lo < 0x8000]
    out = {}
    for k in sorted(sizes, key=lambda k: -sizes[k]):
        r = next(r for r in free if r[1] - r[0] >= sizes[k])
        out[k] = r[0]; r[0] += sizes[k]
    return out


def build(name="rom-mondo-reel", stop=0, frames=None, delays=None):
    frames = frames or frame_list()
    t = tables(frames)
    uniq = []
    for kind, data, _, _ in frames:
        if data and data not in uniq: uniq.append(data)
    blobs = dict(t); blobs.update({f"D{i}": d for i, d in enumerate(uniq)}); blobs["FT"] = bytes(5 * len(frames))
    delays = delays or [1] * len(frames)
    for k in blobs: ADDR.setdefault(k, 0)
    ADDR["WROW"] = ADDR["WROWS"] = WROWS
    wrow = [(0x40 + (r >> 3), [8 >> k if k < 4 else 0x80 >> (k - 4) for k in range(8)][r & 7]) for r in range(64)]
    wrows = bytes(v for pb in wrow + wrow[::-1] for v in pb)
    for it in range(2):
        a = Asm(CODE)
        emit(a, len(frames), stop); code = a.assemble()
        ADDR.update(place({k: len(v) for k, v in blobs.items()}, CODE + len(code)))
        ft = bytearray()
        for (kind, data, _, _), dl in zip(frames, delays):
            d = ADDR[f"D{uniq.index(data)}"] if data else 0
            hi, lo = divmod(max(1, dl) - 1, 256)                    # delay steps = lo + 1 + 256 hi
            assert hi < 256, dl
            ft += bytes([kind, d & 0xFF, d >> 8, (lo + 1) & 0xFF, hi])
        blobs["FT"] = bytes(ft)
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    extrom.wipe(rom1)
    extrom.place(rom1, [(CODE, code), (WROWS, wrows)] + [(ADDR[k], v) for k, v in blobs.items()])
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code), sum(len(v) for v in blobs.values())


def bench(dst, script, env):
    sc = os.path.join(ROOT, "out", "mondo-reel.txt"); open(sc, "w").write(script)
    return subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True, text=True,
                          env=dict(os.environ, BENCH_RAM2K="1", **env)).stderr


def shoot(n, frames=None):
    """The screen after the first n frames."""
    from PIL import Image
    dst, _, _, _ = build("rom-mondo-reel-test", stop=n, frames=frames)
    shot = os.path.join(ROOT, "out", "mondo-reel.pgm")
    bench(dst, f"wait 2500\npress AC\nwait {500 + 150 * n}\nscale 1\nshot {shot}\n", {"BENCH_A": "8000", "BENCH_B": "8000"})
    return (np.array(Image.open(shot)) < 128).astype(np.uint8)[:64, :96]


STEP_CYC = 20                                                       # cycles per delay step


def pace(frames, rounds=3, log=print):
    """Delays that put each frame's end on the 130 bpm schedule (frames' lengths x 1/13 s), measured on the
    emulator: a frame that runs long borrows from the next ones' padding instead of drifting."""
    target = np.cumsum([f[3] * FRAME for f in frames])
    delays = [max(1, (f[3] * FRAME - 60000) // STEP_CYC) for f in frames]
    ms = int(sum(f[3] for f in frames) / B.FPS * 1000 * 1.3) + 2000
    for it in range(rounds):
        p = periods(frames, ms, delays)
        assert len(p) >= len(frames) - 1, len(p)
        render = [pi - STEP_CYC * d for pi, d in zip(p, delays)]
        end = np.cumsum(p[:len(frames) - 1])
        log(f"round {it}: worst drift {int(max(abs(end - target[:len(end)]))) / FRAME:.2f} frames, "
            f"lateness max {int(max(end - target[:len(end)])) / FRAME:.2f}")
        t, out = 0, []
        for i, r in enumerate(render + [render[-1]] * (len(frames) - len(render))):
            d = max(1, int(round((target[i] - t - r) / STEP_CYC)))
            out.append(d); t += r + STEP_CYC * d
        delays = out
    return delays


def periods(frames=None, ms=6000, delays=None):
    dst, labels, _, _ = build("rom-mondo-reel-test", frames=frames, delays=delays)
    err = bench(dst, f"wait 2500\npress AC\nwait {ms}\n", {"BENCH_A": "8000", "BENCH_B": "8000", "BENCH_M": f"{labels['A']:04X}"})
    m = [int(l.split()[1]) for l in err.splitlines() if l.startswith("MARK")]
    return [b - a for a, b in zip(m, m[1:])]


def record_gif(delays, path=os.path.join(HERE, "reelnative.gif"), frames=None):
    """The emulator's screen every 1/13 s (77 ms, GIF delays rounded to keep 130 bpm) through the whole reel."""
    from PIL import Image
    frames = frames or frame_list()
    dst, *_ = build(frames=frames, delays=delays)
    rec = os.path.join(ROOT, "out", "mondo-frames"); os.makedirs(rec, exist_ok=True)
    for fn in os.listdir(rec): os.remove(os.path.join(rec, fn))
    total = int(sum(f[3] for f in frames) / B.FPS * 1000)
    bench(dst, f"wait 2500\nscale 1\npress AC\nrecord {rec} 77\nwait {total}\nrecord off\n", {"BENCH_A": "0000", "BENCH_B": "0000"})
    files = sorted(fn for fn in os.listdir(rec) if fn.endswith(".pgm"))
    imgs = [Image.open(os.path.join(rec, fn)).convert("L").crop((0, 0, W, H)) for fn in files]
    imgs = [Image.fromarray(np.where(np.array(im) < 128, 35, 215).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST)
            for im in imgs]
    ends = [round((k + 1) * 77 / 10) * 10 for k in range(len(imgs))]
    dur = [b - a for a, b in zip([0] + ends, ends)]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=dur, loop=0)
    for fn in files: os.remove(os.path.join(rec, fn))
    return len(imgs)


if __name__ == "__main__":
    fr = frame_list()
    delays = pace(fr)
    dst, labels, ncode, ndata = build(frames=fr, delays=delays)
    print(f"code {ncode} bytes, data {ndata} bytes ({ncode + ndata + 256} with the row table)")
    if "check" in sys.argv[1:]:
        for n in (1, 25, 48, 49, 75, 100, 125, 144, 145, 160, 175, 190, 216, 217, 250, 288, 289, 300, 313, 325, 337, 350, 360, 361, 370, 384, 385, 395, 410, 432, 433, 440, 470, 500, 528, 529, 560, 576, 577, 580, 590, 600, 611, 624):
            print(n, fr[n - 1][0], "pixel diffs", int((shoot(n, fr) != fr[n - 1][2]).sum()), flush=True)
    if "gif" in sys.argv[1:]: print("gif frames", record_gif(delays, frames=fr))

