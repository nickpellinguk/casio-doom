#!/usr/bin/env python3
"""Vector circles and ellipses, native: the quadrant generators and the walker (model.py's integer algorithms).

Frame buffer: one RAM page per 8-row band (FBP + band), a byte per column, in the LCD's own format (rows 0-3 the
low nibble and 4-7 the high, MSB first; a set bit is black), so showing it is plain block copies. Around it, guard
space: the page tails (columns 96-255) and 8 pages above and below, so shapes running off the screen are drawn
there and cost nothing to clip (a centre within the screen, radii up to 64).

GEN_C: a circle's quadrant as step codes (bit 0: x moves out, bit 1: y moves in) at QL; N codes, the first point on
the axis NZ. WALK: the quadrant four times from the centre's top and bottom, mirrored, the cursor I0 (low byte the
column, high byte the band's page) and the row's mask, every move incremental; each pixel XORed once.

    python3 examples/ovals/native.py       # draw a test scene, check it against the model, time it
"""
import os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import numpy as np
from asm import Asm, CMD, DAT
import model as M

CODE = 0x1800
HOOK = 0x7138
FBP = 0x48                        # the visible bands' pages ($48..$4F); guards $40..$47, $50..$57
QL = 0x5800                       # the quadrant's step codes
VAR = 0x5900                      # N, NZ
MASKT = 0x2F00                    # ROM: per row in the band, its bit in the LCD byte
SCENE = 0x2E00                    # ROM: the test scene: (cx, cy, r) ..., then $FF


def mask(r): return 1 << (3 - r) if r < 4 else 1 << (11 - r)


def emit_cls(a):
    """CLS: the visible bands white (a set bit is black)."""
    a.label("CLS")
    for r in range(8): a.ld(0x48 + r, 0)
    for p in range(8):
        a.ldw(2, ((FBP + p) << 8) - 1)
        for _ in range(12): a.stm(0x48, 0x4F, ireg=2)
    a.rtn()


def emit_show(a):
    """SHOW: the bands to the LCD, four to each controller."""
    a.label("SHOW")
    for half in (0, 1):
        a.ld(0x40, 0x02 | (((0x4 << 1) | half) << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        for p in range(4):
            a.ldw(0, (FBP + 4*half + p) << 8)
            for _ in range(12): a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT)
    a.rtn()


def emit_gen_c(a):
    """GEN_C: bank-1 $5C = r (0 .. 120) -> QL, N, NZ. The midpoint octant (x, y; d 16-bit signed), its steps
    forward while the new point stays on the octant (x <= y); the junction step if it ended at y = x + 1; then the
    octant mirrored about the diagonal, backwards (code c -> 2 | c >> 1)."""
    X, Y, DL, DH, NF, X1, Y1, C = 0x40, 0x41, 0x42, 0x43, 0x44, 0x46, 0x45, 0x47
    a.label("GEN_C")
    a.ldw(2, QL - 1); a.ld(X, 0); a.movrr0(0x1D, 0x5C); a.movrr(Y, 0x1D); a.ld(NF, 0)
    a.ld(DL, 1); a.subrr(DL, 0x1D); a.ld(DH, 0); a.jmp("gc_t", cc="C", neg=True); a.ld(DH, 0xFF)   # d = 1 - r
    a.jmp("gc_t")
    a.label("gc_l")
    a.movrr0(0x1D, Y); a.movrr(Y1, 0x1D); a.ld(C, 1)
    a.movrr0(0x1D, DH); a.movrr(0x48, 0x1D); a.an(0x48, 0x80); a.jmp("gc_p", cc="NZ", neg=True)   # d >= 0
    a.movrr0(0x02, X); a.ld0(0x03, 0); a.biu(0x02); a.ad(0x02, 3); a.addm(DL, 0x02, 2); a.jmp("gc_x")   # d += 2x + 3
    a.label("gc_p")                                                               # d += 2 (x - y) + 5; y - 1
    a.movrr0(0x1D, Y); a.movrr(0x48, 0x1D); a.movrr0(0x1D, X); a.subrr(0x48, 0x1D)   # y - x (0 .. 120)
    a.movrr0(0x1D, 0x48); a.ld(0x48, 0); a.subrr(0x48, 0x1D); a.ld(0x49, 0)       # x - y, 16-bit
    a.jmp("gc_s", cc="C", neg=True); a.ld(0x49, 0xFF); a.label("gc_s")
    a.movrr0(0x02, 0x48); a.movrr0(0x03, 0x49); a.addm(DL, 0x02, 2); a.addm(DL, 0x02, 2)
    a.ld0(0x02, 5); a.ld0(0x03, 0); a.addm(DL, 0x02, 2)
    a.sb(Y1, 1); a.ld(C, 3)
    a.label("gc_x")
    a.movrr0(0x1D, X); a.movrr(X1, 0x1D); a.sb(X1, 0xFF)                          # x + 1
    a.movrr0(0x1D, X1); a.movrr(0x48, 0x1D); a.movrr0(0x1D, Y1); a.subrr(0x48, 0x1D)   # x' - y' > 0: past the octant
    a.jmp("gc_k", cc="C"); a.an(0x48, 0xFF); a.jmp("gc_e", cc="NZ")
    a.label("gc_k")
    a.st_inc(C, 2); a.sb(NF, 0xFF)
    a.movrr0(0x1D, X1); a.movrr(X, 0x1D); a.movrr0(0x1D, Y1); a.movrr(Y, 0x1D)
    a.label("gc_t")
    a.movrr0(0x1D, X); a.movrr(0x48, 0x1D); a.movrr0(0x1D, Y); a.subrr(0x48, 0x1D)    # x < y: on
    a.jmp("gc_l", cc="C")
    a.label("gc_e")                                                               # the last point (x, y), x <= y
    a.movrr0(0x1D, NF); a.movrr(0x5D, 0x1D); a.biu(0x5D)                          # N = 2 NF (+ 1)
    a.movrr0(0x1D, X); a.movrr(0x48, 0x1D); a.movrr0(0x1D, Y); a.subrr(0x48, 0x1D)
    a.jmp("gc_r", cc="NZ", neg=True)                                              # x == y: no junction
    a.ld(C, 3); a.st_inc(C, 2); a.sb(0x5D, 0xFF)
    a.label("gc_r")
    a.movrr0(0x1D, NF); a.movrr(C, 0x1D); a.an(C, 0xFF); a.jmp("gc_f", cc="NZ", neg=True)
    a.movrr0(0x39, NF); a.ld(0x79, QL >> 8)                                       # IY = QL + NF (QL's low byte 0)
    a.label("gc_m")
    a.sbw(1, 1); a.ld_io(0x10, 1, 0); a.movrr(0x48, 0x10); a.shr(0x48, 1); a.sb(0x48, 0xFE)   # 2 | c >> 1
    a.st_inc(0x48, 2); a.sb(C, 1); a.jmp("gc_m", cc="NZ")
    a.label("gc_f")
    a.movrr0(0x1D, 0x5D); a.movrr(0x5E, 0x1D)                                     # NZ = N (the last point)
    a.ldw(1, VAR - 1); a.stm(0x5D, 0x5E, ireg=1)
    a.rtn()


QUADS = ((1, 1), (-1, 1), (1, -1), (-1, -1))


def emit_walk(a):
    """WALK: bank-1 $5A cx, $5B cy, $5C ry; the quadrant at QL (N, NZ at VAR), four times."""
    a.label("WALK")
    for q, (sx, sy) in enumerate(QUADS):
        t = f"w{q}"
        a.ldw(1, VAR); a.ldm(0x5D, 0x5E, ireg=1)                                  # N, NZ
        if sy > 0: a.movrr0(0x1D, 0x5D); a.movrr(0x59, 0x1D); a.sb(0x59, 0xFF)    # points: N + 1
        else: a.movrr0(0x1D, 0x5E); a.movrr(0x59, 0x1D)                           #         NZ (the axis: the top's)
        a.an(0x59, 0xFF); a.jmp(t + "z", cc="NZ", neg=True)
        a.movrr0(0x1D, 0x5B); a.movrr(0x50, 0x1D); a.sb(0x50, 0xC0)               # yb = cy + 64 - sy ry
        a.movrr0(0x1D, 0x5C)
        if sy > 0: a.subrr(0x50, 0x1D)
        else: a.addrr(0x50, 0x1D)
        a.movrr0(0x14, 0x50); a.an0(0x14, 7)                                      # the row in its band
        a.movrr0(0x1D, 0x50); a.movrr(0x51, 0x1D); a.shr(0x51, 3); a.sb(0x51, 0x100 - (FBP - 8))
        a.movrr0(0x1D, 0x51); a.movrr(0x78, 0x1D); a.movrr0(0x38, 0x5A)           # I0: the band's page, the column
        a.ldw(2, MASKT); a.ld_ro(0x58, 0x14, ireg=2)
        a.ldw(1, QL)
        if sx < 0: a.jmp(t + "n")                                                 # (0, ry): the +x quadrants'
        a.label(t + "l")
        a.ld_io(0x10, 0, 0); a.xrm0(0x10, 0x58, 1); a.st_io(0x10, 0, 0)          # plot (XOR)
        a.label(t + "n")
        a.sb(0x59, 1); a.jmp(t + "z", cc="NZ", neg=True)
        a.ldm(0x57, 0x57, ireg=1)
        a.rod(0x57); a.jmp(t + "y", cc="C", neg=True); a.ad(0x38, sx & 0xFF)      # x moves
        a.label(t + "y")
        a.rod(0x57); a.jmp(t + "l", cc="C", neg=True)                             # y moves: the row, the band
        if sy > 0:
            a.ad(0x14, 1); a.an0(0x14, 7); a.jmp(t + "m", cc="NZ"); a.sb(0x78, 0xFF)
        else:
            a.ad(0x14, 7); a.an0(0x14, 7); a.movrr(0x56, 0x14); a.xr(0x56, 7); a.jmp(t + "m", cc="NZ"); a.sb(0x78, 1)
        a.label(t + "m"); a.ld_ro(0x58, 0x14, ireg=2); a.jmp(t + "l")
        a.label(t + "z")
    a.rtn()


SCN = 0x5902                      # RAM: the scene pointer


def emit_main(a):
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.cal("CLS")
    a.label("A")
    a.ld(0x40, SCENE & 0xFF); a.ld(0x41, SCENE >> 8); a.ldw(2, SCN - 1); a.stm(0x40, 0x41, ireg=2)
    a.label("m_l")
    a.ldw(1, SCN); a.ldm(0x40, 0x41, ireg=1); a.movrr0(0x39, 0x40); a.movrr0(0x1D, 0x41); a.movrr(0x79, 0x1D)
    a.ldm(0x5A, 0x5C, ireg=1)                                                     # cx, cy, r
    a.movrr0(0x1D, 0x5A); a.movrr(0x56, 0x1D); a.xr(0x56, 0xFF); a.jmp("m_e", cc="NZ", neg=True)
    a.movrr(0x40, 0x39); a.movrr0(0x1D, 0x79); a.movrr(0x41, 0x1D)
    a.ldw(2, SCN - 1); a.stm(0x40, 0x41, ireg=2)
    a.cal("GEN_C"); a.cal("WALK"); a.jmp("m_l")
    a.label("m_e")
    a.label("B")
    a.cal("SHOW")
    a.label("H"); a.jmp("H")


def build(scene, name="rom-ovals"):
    a = Asm(CODE)
    emit_main(a); emit_cls(a); emit_show(a); emit_gen_c(a); emit_walk(a)
    code = a.assemble(); assert CODE + len(code) <= SCENE
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    r = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    r[CODE:CODE + len(code)] = code
    sc = b"".join(bytes([cx & 0xFF, cy & 0xFF, rr]) for cx, cy, rr in scene) + b"\xff"
    r[SCENE:SCENE + len(sc)] = sc
    r[MASKT:MASKT + 8] = bytes(mask(k) for k in range(8))
    r[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(r)
    return dst, a.labels, len(code)


def run(dst, labels, shot):
    sc = os.path.join(ROOT, "out", "ovals.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait 3000\nscale 1\nshot {shot}\n")
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr
    cyc = next(int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH "))
    from PIL import Image
    img = np.array(Image.open(shot).convert("L"))
    return cyc, (img < 128).astype(np.uint8)


def model_image(scene):
    img = np.zeros((64, 96), np.uint8)
    for cx, cy, r in scene: M.plot_shape(img, cx, cy, r, r)
    return img


if __name__ == "__main__":
    scene = [(48, 32, 30), (48, 32, 20), (30, 20, 12), (70, 44, 25), (5, 60, 40), (90, 5, 9), (48, 32, 0), (20, 50, 1)]
    dst, labels, cs = build(scene)
    cyc, got = run(dst, labels, os.path.join(ROOT, "out", "ovals.pgm"))
    want = model_image(scene)
    px = sum(len(M.quadrant_points(M.circle_codes(r), r, r))*4 for _, _, r in scene)
    print(f"code {cs} bytes; {cyc:,} cycles for {len(scene)} circles (~{px} pixels incl. off-screen): "
          f"{cyc / px:.0f} a pixel; pixel diffs vs model: {int((got != want).sum())}")
