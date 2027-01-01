#!/usr/bin/env python3
"""Circles up to radius 31, outline (CIRO) and XOR fill (CIRF), native; model.py's row tables.

Frame buffer: one RAM page per 8-row band (FBP + band), a byte per column in the LCD's own order (rows 0-3 the
low nibble, 4-7 the high, top first), so SHOW sends it as it is. A row step swaps the cursor's mask's nibbles
(4 cycles each way): swapped, row k is bit $80 >> k, so the step is one shift and the band's edge its carry.
Guards: 4 pages above and below, columns 96..255 of each page; a shape is drawn there when off the screen
(centre on the screen, r <= 31), so nothing is clipped, except the fill's left edge, clamped to column 0.

A circle walks its rows (w, lenR, lenL) from the centre with two cursors: IX up (mask MU) and IZ down (MD).

    python3 examples/ovals/native.py         # check a scene against the model in both modes; time them
"""
import os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import numpy as np
from asm import Asm, CMD, DAT
from extrom import wipe, place
import model as M

CODE = 0x8000                     # high ROM
HOOK = 0x7138
FBP = 0x48                        # visible bands $48..$4F; guards $44..$47, $50..$53
MASKT = 0x3000                    # ROM: row k's bit (the LCD's order)
RTAB = 0x3010                     # ROM: per radius, its rows' address (lo, hi)
ROWT = 0x3100                     # ROM: the rows, (w, lenR, lenL)
SCENE = 0x3800                    # ROM: (cx, cy, r) ..., $FF
SCN = 0x5900                      # RAM: the scene pointer
MU, MD = 0x58, 0x60               # the cursors' row masks (bank 1; 8-aligned for XRM0)
CX, CY, R = 0x5A, 0x5B, 0x5C


def lcdbit(k): return 1 << (3 - k) if k < 4 else 1 << (11 - k)      # row k of a band in the LCD's byte


def jz(a, reg, lab): a.an(reg, 0xFF); a.jmp(lab, cc="NZ", neg=True)


def emit_show(a, fill):
    """SHOW: the bands to the LCD (the running XOR along each row first, if fill), clearing them."""
    a.label("SHOWF" if fill else "SHOW")
    t = "sf" if fill else "so"
    a.ldm_fill(0x70, 0x77, 0)
    a.ldw(0, FBP << 8); a.ldw(2, (FBP << 8) - 1)
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x46, 4)
        a.label(f"{t}x{half}"); a.ld0(0x38, 0); a.ld(0x47, 12); a.ld0(0x30, 0)
        a.movrr0(0x1D, 0x78); a.movrr(0x7A, 0x1D); a.sb(0x7A, 1); a.ld0(0x3A, 0xFF)   # the clear: one behind
        a.label(f"{t}y{half}")
        a.ldm(0x48, 0x4F, ireg=0)
        if fill:
            a.xorrr(0x48, 0x30)
            for k in range(7): a.movrr0(0x31, 0x48 + k); a.xorrr(0x49 + k, 0x31)
            a.movrr0(0x30, 0x4F)
        a.stlem(0x48, 0x4F, DAT); a.stm(0x70, 0x77, ireg=2)
        a.sb(0x47, 1); a.jmp(f"{t}y{half}", cc="NZ")
        a.sb(0x78, 0xFF); a.sb(0x46, 1); a.jmp(f"{t}x{half}", cc="NZ")
    a.rtn()


def emit_circle(a, fill):
    """CIRO / CIRF: the circle (CX, CY, R)."""
    t = "cf" if fill else "co"
    a.label("CIRF" if fill else "CIRO")
    # the rows: IY = RTAB[r]
    a.ldw(1, RTAB); a.movrr0(0x16, R); a.biu(0x16)
    a.ld_ro(0x4A, 0x16, ireg=1); a.ad(0x16, 1); a.ld_ro(0x4B, 0x16, ireg=1)
    a.movrr0(0x39, 0x4A); a.movrr0(0x1D, 0x4B); a.movrr(0x79, 0x1D)
    # the cursors at the centre row
    a.movrr0(0x16, CY); a.an0(0x16, 7); a.ldw(2, MASKT); a.ld_ro(MU, 0x16, ireg=2)
    a.movrr0(0x1D, MU); a.movrr(MD, 0x1D)
    a.movrr0(0x1D, CY); a.movrr(0x4C, 0x1D); a.shr(0x4C, 3); a.sb(0x4C, (-FBP) & 0xFF)
    a.movrr0(0x1D, 0x4C); a.movrr(0x78, 0x1D); a.movrr(0x7A, 0x1D)
    a.movrr0(0x1D, R); a.movrr(0x4D, 0x1D); a.sb(0x4D, 0xFF)                      # rows: r + 1
    a.ld(0x4E, 0)                                                                 # 0: the centre row (up only)
    a.label(t + "r")
    a.ldm(0x40, 0x42, ireg=1)                                                     # w, lenR, lenL
    a.movrr0(0x1D, CX); a.movrr0(0x1E, 0x40)
    a.movrr(0x44, 0x1D); a.subrr(0x44, 0x1E)                                      # cx - w
    if fill:
        a.jmp(t + "c", cc="C", neg=True); a.ld(0x44, 0); a.label(t + "c")
        a.movrr(0x45, 0x1D); a.addrr(0x45, 0x1E); a.sb(0x45, 0xFF)                # cx + w + 1
    else:
        a.movrr(0x45, 0x1D); a.addrr(0x45, 0x1E); a.sb(0x45, 0xFF)
        a.movrr0(0x1E, 0x41); a.subrr(0x45, 0x1E)                                 # cx + w + 1 - lenR
    for cur, m in ((0, MU), (2, MD)):
        lo = 0x38 | cur; u = f"{t}{cur}"
        if cur == 2: jz(a, 0x4E, t + "n")                                         # the centre row: once
        if fill:
            for c in (0x44, 0x45):
                a.movrr0(lo, c); a.ld_io(0x10, cur, 0); a.xrm0(0x10, m, 1); a.st_io(0x10, cur, 0)
        else:
            for c, n in ((0x44, 0x42), (0x45, 0x41)):
                v = f"{u}{c:02x}"
                a.movrr0(lo, c); a.movrr0(0x1D, n); a.movrr(0x4F, 0x1D); jz(a, 0x4F, v + "e")
                a.label(v)
                a.ld_io(0x10, cur, 0); a.xrm0(0x10, m, 1); a.st_io(0x10, cur, 0)
                a.ad(lo, 1); a.sb(0x4F, 1); a.jmp(v, cc="NZ")
                a.label(v + "e")
    a.label(t + "n")
    a.ld(0x4E, 1)
    # a row step: the masks are in the LCD's order; swapped, a row is one shift and the band's edge its carry
    a.swp(MU); a.biu(MU); a.jmp(t + "u", cc="C", neg=True); a.ld(MU, 1); a.sb(0x78, 1); a.label(t + "u"); a.swp(MU)
    a.swp(MD); a.clc(); a.rod(MD); a.jmp(t + "d", cc="C", neg=True); a.ld(MD, 0x80); a.sb(0x7A, 0xFF)
    a.label(t + "d"); a.swp(MD)
    a.sb(0x4D, 1); a.jmp(t + "r", cc="NZ")
    a.rtn()


# ---------------------------------------------------------------- the fast path: compiled row routines
#
# IX and IZ sit at column cx of the up and down rows for the whole circle; a row is one call of a straight-line
# routine for its shape, XORing its pixels at immediate offsets (ld_io / st_io +- k) on both rows: no column
# setup, no loops. Outline: 63 shapes (w, n) over radii 0..31, the runs [-w, -w + n - 1] and [w - n + 1, w] (the top
# row: n = w, plus the centre pixel after); fill: 32 shapes, the toggles at -w and w + 1. The centre row runs with
# the down cursor's mask 0. The fill's left toggle is not clamped: circles with cx < r take the slow path (CIRF).

ROUT = 0x8800                     # ROM: the row routines
RTAB2 = 0xA100                    # ROM: per radius, its row-address list's address
ROWT2 = 0xA140                    # ROM: the row-address lists


def row_shapes(fill):
    """Per radius, per row, its shape key."""
    out = []
    for r in range(M.RMAX + 1):
        rr = []
        for dy, (w, nr, nl) in enumerate(M.ROWS[r]):
            rr.append(("f", w) if fill else ("o", w, nr if dy < r else w))
        out.append(rr)
    return out


def routines(fill):
    keys = sorted({k for rr in row_shapes(fill) for k in rr})
    a = Asm(ROUT); addr = {}
    for k in keys:
        a.label(str(k))
        offs = [-k[1], k[1] + 1] if fill else list(range(k[1] - k[2] + 1, k[1] + 1)) + list(range(-k[1], -k[1] + k[2]))
        for cur, m in ((0, MU), (2, MD)):
            for o in offs:
                a.ld_io(0x10, cur, abs(o), minus=o < 0); a.xrm0(0x10, m, 1); a.st_io(0x10, cur, abs(o), minus=o < 0)
        a.rtn()
    code = a.assemble()
    return code, {k: a.labels[str(k)] for k in keys}


def tables_fast(fill, addr):
    lists, la = b"", []
    for rr in row_shapes(fill):
        la.append(ROWT2 + len(lists)); lists += b"".join(bytes([addr[k] & 0xFF, addr[k] >> 8]) for k in rr)
    assert ROWT2 + len(lists) <= 0xB000, hex(ROWT2 + len(lists))
    return [(RTAB2, b"".join(bytes([x & 0xFF, x >> 8]) for x in la)), (ROWT2, lists)]


def emit_fast(a, fill):
    """CFAST: the circle (CX, CY, R) by row routines."""
    t = "ff" if fill else "fo"
    a.label("CFAST")
    if fill:                                                                      # cx < r: the clamped slow path
        a.movrr0(0x1D, CX); a.movrr(0x4F, 0x1D); a.movrr0(0x1D, R); a.subrr(0x4F, 0x1D)
        a.jmp("CIRF", cc="C")
    a.ldw(1, RTAB2); a.movrr0(0x16, R); a.biu(0x16)
    a.ld_ro(0x4A, 0x16, ireg=1); a.ad(0x16, 1); a.ld_ro(0x4B, 0x16, ireg=1)
    a.movrr0(0x39, 0x4A); a.movrr0(0x1D, 0x4B); a.movrr(0x79, 0x1D)
    a.movrr0(0x16, CY); a.an0(0x16, 7); a.ldw(2, MASKT); a.ld_ro(MU, 0x16, ireg=2)
    a.movrr0(0x1D, CY); a.movrr(0x4C, 0x1D); a.shr(0x4C, 3); a.sb(0x4C, (-FBP) & 0xFF)
    a.movrr0(0x1D, 0x4C); a.movrr(0x78, 0x1D); a.movrr(0x7A, 0x1D)
    a.movrr0(0x38, CX); a.movrr0(0x3A, CX)
    a.ld(MD, 0)                                                                   # the centre row: once
    a.ldm(0x40, 0x41, ireg=1); a.movrr0(0x1B, 0x40); a.cal(t + "go")
    a.movrr0(0x1D, MU); a.movrr(MD, 0x1D)
    a.movrr0(0x1D, R); a.movrr(0x4D, 0x1D); jz(a, 0x4D, t + "e")
    a.label(t + "r")
    a.swp(MU); a.biu(MU); a.jmp(t + "u", cc="C", neg=True); a.ld(MU, 1); a.sb(0x78, 1); a.label(t + "u"); a.swp(MU)
    a.swp(MD); a.clc(); a.rod(MD); a.jmp(t + "d", cc="C", neg=True); a.ld(MD, 0x80); a.sb(0x7A, 0xFF)
    a.label(t + "d"); a.swp(MD)
    a.ldm(0x40, 0x41, ireg=1); a.movrr0(0x1B, 0x40); a.cal(t + "go")
    a.sb(0x4D, 1); a.jmp(t + "r", cc="NZ")
    if not fill:                                                                  # the top and bottom centre pixels
        a.ld_io(0x10, 2, 0); a.xrm0(0x10, MD, 1); a.st_io(0x10, 2, 0)
    a.label(t + "e")
    if not fill:
        a.ld_io(0x10, 0, 0); a.xrm0(0x10, MU, 1); a.st_io(0x10, 0, 0)
    a.rtn()
    a.label(t + "go"); a.ijmp(0x1B, 0x41)


def emit_main(a, fill):
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ldm_fill(0x70, 0x77, 0); a.ldw(2, ((FBP - 4) << 8) - 1); a.ld(0x46, 16 * 32)if False else None
    a.ld(0x46, 16); a.label("cl_p"); a.ld(0x47, 32); a.label("cl_b"); a.stm(0x70, 0x77, ireg=2)
    a.sb(0x47, 1); a.jmp("cl_b", cc="NZ"); a.sb(0x46, 1); a.jmp("cl_p", cc="NZ")   # pages $44..$53 white
    a.label("A")
    a.ldw(1, SCENE)
    a.label("m_l")
    a.ldm(CX, R, ireg=1)
    a.movrr0(0x1D, CX); a.movrr(0x56, 0x1D); a.xr(0x56, 0xFF); a.jmp("m_e", cc="NZ", neg=True)
    a.movrr(0x40, 0x39); a.movrr0(0x1D, 0x79); a.movrr(0x41, 0x1D)
    a.ldw(2, SCN - 1); a.stm(0x40, 0x41, ireg=2)
    a.cal("CFAST")
    a.ldw(2, SCN); a.ldm(0x40, 0x41, ireg=2); a.movrr0(0x39, 0x40); a.movrr0(0x1D, 0x41); a.movrr(0x79, 0x1D)
    a.jmp("m_l")
    a.label("m_e")
    a.label("B")
    a.cal("SHOWF" if fill else "SHOW")
    a.label("C")
    a.label("H"); a.jmp("H")


def tables():
    rows, addr, rt = b"", [], b""
    for r in range(M.RMAX + 1):
        addr.append(ROWT + len(rows)); rows += b"".join(bytes(x) for x in M.ROWS[r])
    rt = b"".join(bytes([x & 0xFF, x >> 8]) for x in addr)
    assert ROWT + len(rows) <= SCENE
    return [(MASKT, bytes(lcdbit(k) for k in range(8))), (RTAB, rt), (ROWT, rows)]


def assemble(fill, main):
    """main(a): the caller's main; returns (code blobs, labels)."""
    rcode, raddr = routines(fill)
    a = Asm(CODE)
    main(a); emit_show(a, fill); emit_circle(a, fill); emit_fast(a, fill)
    code = a.assemble(); assert CODE + len(code) <= ROUT; assert ROUT + len(rcode) <= 0x9FD0, hex(len(rcode))
    return [(CODE, code), (ROUT, rcode)] + tables() + tables_fast(fill, raddr), a.labels, len(code) + len(rcode)


def build(scene, fill, name="rom-ovals"):
    blobs, labels, size = assemble(fill, lambda a: emit_main(a, fill))
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    r = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    wipe(r)
    sc = b"".join(bytes(s) for s in scene) + b"\xff"
    place(r, blobs + [(SCENE, sc)])
    r[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(r)
    return dst, labels, size


def run(dst, labels, shot, a="A", b="B"):
    sc = os.path.join(ROOT, "out", "ovals.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait 3000\nscale 1\nshot {shot}\n")
    env = dict(os.environ, BENCH_A=f"{labels[a]:04X}", BENCH_B=f"{labels[b]:04X}")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr
    cyc = next(int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH "))
    from PIL import Image
    return cyc, (np.array(Image.open(shot).convert("L")) < 128).astype(np.uint8)


def model_image(scene, fill):
    img = np.zeros((64, 96), np.uint8)
    for cx, cy, r in scene: (M.fill_edges if fill else M.outline)(img, cx, cy, r)
    return M.run_xor(img) if fill else img


SCENE_T = [(48, 32, 31), (48, 32, 20), (30, 20, 12), (70, 44, 25), (5, 60, 31), (90, 5, 9), (48, 32, 0), (20, 50, 1),
           (0, 0, 31), (95, 63, 17), (60, 10, 30)]

if __name__ == "__main__":
    shot = os.path.join(ROOT, "out", "ovals.pgm")
    for fill in (False, True):
        dst, labels, cs = build(SCENE_T, fill)
        cyc, got = run(dst, labels, shot)
        cs2, _ = run(dst, labels, shot, "B", "C")
        print(f"{'fill' if fill else 'outline'}: code {cs} bytes; {len(SCENE_T)} circles {cyc:,} cycles, show {cs2:,}; "
              f"pixel diffs vs model: {int((got != model_image(SCENE_T, fill)).sum())}")
