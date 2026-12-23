"""Mondo Casio reel, natively: the sub-demos of reel.py, run live on the calculator at 130 bpm.

One frame table drives the reel: per frame a renderer, its data, and a delay that pads the frame to its
length (1/13 s; 2/13 s for the tunnels, which run at half rate: 3 frames a beat).

Renderers
  lines    hand, squares, nested squares: polylines from ROM, drawn by Bresenham into the frame buffer and
           sent to the LCD. A polyline can be drawn at up to 4 places along its row at once (a grid's squares
           are identical): one walk of the line, a pixel written at each place.

Frame buffer: band b at $4000 + 256b, column x at +8 + x, row r of a band bit $80 >> r (the LCD copy swaps
nibbles, as the space engine's does).

    python3 examples/mondo/reelnative.py              build out/rom-mondo-reel, check frames against the models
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
    import reel
    out = []
    t0 = reel.title(0)
    out.append((K_TITLE, enc_recs(title_recs()), t0, HOLD))
    for k in range(1, 48 // HOLD): out.append((K_TITLE | 0x40, b"", t0, HOLD))
    parts = dict(line_frames())
    for p in parts["hand"]: out.append((K_LINES, enc_lines(p), ref_lines(p), 1))
    for t in range(48):
        out.append((K_WORDS | (0x80 if t == 0 else 0), enc_recs(B.records(B.size(t), B.text(t))), B.frame(t), 1))
    for name in ("squares", "rings"):
        for p in parts[name]: out.append((K_LINES, enc_lines(p), ref_lines(p), 1))
    return out


K_LINES, K_WORDS, K_TITLE = 0, 1, 2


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
    a.movrr(0x4F, 0x10); a.an(0x4F, 0x3F); a.jmp("k_lines", cc="NZ", neg=True)
    a.sb(0x4F, 1); a.jmp("k_words", cc="NZ", neg=True)
    a.ldm(0x5A, 0x5A, ireg=0); a.ldw(1, ADDR["WROW"]); a.cal("edges"); a.cal("show_t"); a.jmp("B")
    a.label("k_words")
    a.ldm(0x5A, 0x5A, ireg=0); a.ldw(1, ADDR["WROW"]); a.cal("edges"); a.cal("show_w"); a.jmp("B")
    a.label("k_lines"); a.cal("lines"); a.cal("show_plain")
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
    emit_lines(a); emit_show_plain(a)


def tables(frames):
    t = {"WROW": bytes(v for r in range(64) for v in (0x40 + (r >> 3), [8 >> k if k < 4 else 0x80 >> (k - 4) for k in range(8)][r & 7])),
         "ROW": bytes(v for r in range(64) for v in (0x40 + (r >> 3), 0x80 >> (r & 7), r & 7, 0)), "OPL": bytes(36), "OPH": bytes(36),
         "TOPM": bytes(0xFF >> r for r in range(8)), "BOTK": bytes((0xFF << (8 - k)) & 0xFF for k in range(9))}
    return t


def free_ranges():
    """Blank external ROM, as CPU ranges: the freed $8000-$BFFF window and rom1's empty low 16 KB."""
    return [list(r) for r in extrom.high_free()] + [[0x1000, 0x4000]]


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
    for it in range(2):
        a = Asm(CODE)
        emit(a, len(frames), stop); code = a.assemble()
        blobs["OPL"], blobs["OPH"] = opjt(a.labels)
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
    extrom.place(rom1, [(CODE, code)] + [(ADDR[k], v) for k, v in blobs.items()])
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


def periods(frames=None, ms=6000, delays=None):
    dst, labels, _, _ = build("rom-mondo-reel-test", frames=frames, delays=delays)
    err = bench(dst, f"wait 2500\npress AC\nwait {ms}\n", {"BENCH_A": "8000", "BENCH_B": "8000", "BENCH_M": f"{labels['A']:04X}"})
    m = [int(l.split()[1]) for l in err.splitlines() if l.startswith("MARK")]
    return [b - a for a, b in zip(m, m[1:])]


if __name__ == "__main__":
    fr = frame_list()
    dst, labels, ncode, ndata = build(frames=fr)
    print(f"code {ncode} bytes, data {ndata} bytes")
