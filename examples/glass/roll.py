#!/usr/bin/env python3
"""Glass ball rolling across a checkerboard, native, worked out live with the array ops.

Only the empty board is stored as a picture (768 LCD bytes), copied to the
frame buffer once. The ball lives in
a 48-column box that slides one column a frame (LCD bytes are vertical, so a
one-pixel move is a one-byte move). For every 8-byte run of the box that
shows glass the ROM holds 9 masks of 8 bytes (see roll_model): the 4 bit planes of U, where the
floor shows (A), the fixed half of the check parity (VB), black ring plus
shadow dither for even and odd positions (KD0, KD1) and the ball's outline
inverted (MN); a run with no glass keeps only the last three. Per run, 64 pixels at a time:

    C  = U0, or 0                    ; carry chain of U + pos, bits 0..2:
    C  = U1 | C  or  U1 & C          ;   OR where pos has the bit, AND where not
    C  = U2 | C  or  U2 & C
    C ^= U3 ^ INV                    ; bit 3 (INV = $FF when pos has bit 3)
    C  = (C & A) ^ VB | KD           ; checks seen through the glass, ring, shadow
    FB = (board & MN) | C

with `ldm` and the 8-byte `andm`/`orm`/`xrm` (6 + 4n cycles for 8 lanes of 8
pixels). Then the frame buffer goes to the LCD.

    python3 examples/glass/roll.py [--gif out.gif]     build out/rom-roll, check frames
"""
import os, subprocess, sys, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, os.pardir, os.pardir, "tools"))
import numpy as np
from asm import Asm, CMD, DAT
import logkernel as Kn
import drawkernel as D
import extrom as XR
import roll_model as M

ROOT = Kn.ROOT
HOOK, CODE = 0x7138, 0x8000
BG, DATA = 0x0000, 0x0300
DLY = 0x1600                              # padding per pos: hi bytes at $1600 + pos, lo at $1700 + pos
FB = 0x4000
NC = M.BW // 8                            # 8-byte runs per band
PERIOD_N = 2 * (M.NPOS - 1)               # frames there and back
MS = int(os.environ.get("MS", "56"))         # milliseconds a frame (a whole number keeps the recorder in step)
PERIOD = 910 * MS
FPS = 1000 / MS

POS, DIR, BANDS, RUNS, TMP = 0x43, 0x44, 0x45, 0x46, 0x47      # bank 1
B0, B1, B2 = 0x58, 0x59, 0x5E                                  # pos bits 0..2 (0 or not)
INV, ZERO = 0x60, 0x68                                         # bank-1 runs
X, F = 0x48, 0x50                                              # bank-1 runs: a mask, the frame buffer
C, MN = 0x20, 0x28                                             # bank-0 runs
T0 = 0x10


def pack(img):
    out = bytearray(768)
    for b in range(8):
        for x in range(96):
            v = 0
            for w in range(8):
                if img[8 * b + w, x]: v |= (0x8 >> (w % 4)) << (4 * (w // 4))
            out[b * 96 + x] = v
    return bytes(out)


def column_byte(col):                     # 8 rows (top first) -> LCD byte
    return sum(((0x8 >> (w % 4)) << (4 * (w // 4))) for w in range(8) if col[w])


def data(mk):
    U = mk['U'].astype(int)
    rows = np.arange(8 * M.NB)[:, None]; cols = np.arange(M.BW)[None, :]
    D0 = ((cols + rows + M.X0) % 2).astype(np.uint8)              # screen dither at even pos
    planes = [(U >> k) & 1 for k in range(4)] + [mk['A'], mk['VB'] & mk['A'],
              mk['K'] | (mk['SH'] & D0), mk['K'] | (mk['SH'] & (1 - D0)), 1 - mk['M']]
    out = bytearray()
    for b in range(M.NB):
        for c in range(NC):
            full = mk['A'][8 * b:8 * b + 8, 8 * c:8 * c + 8].any()
            out.append(1 if full else 0)                          # runs with no glass skip the planes
            for p in planes if full else planes[6:]:
                out += bytes(column_byte(p[8 * b:8 * b + 8, 8 * c + x]) for x in range(8))
    return bytes(out)


def emit(stop_after=None):
    a = Asm(CODE); L = Kn.L
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    for r in range(ZERO, ZERO + 8): a.ld(r, 0)
    a.ld(POS, 0); a.ld(DIR, 1)
    if stop_after is not None: a.ld(0x5C, stop_after & 0xFF); a.ld(0x5D, stop_after >> 8)
    a.ldw(0, BG); a.ldw(2, FB - 1); a.ld(RUNS, 96)                 # board -> frame buffer, once: the box's
    a.label("bg")                                                     # outer columns are always bare board,
    a.ldm(X, X + 7, ireg=0, bank1=True); a.stm(X, X + 7, ireg=2, bank1=True)   # so the column it leaves
    a.sb(RUNS, 1); a.jmp("bg", cc="NZ")                               # behind is already right
    a.label("frame")
    a.label("A")
    # this frame's pos: bits 0..2 as flags, bit 3 as an 8-byte run of 0 or $FF
    for r, m in ((B0, 1), (B1, 2), (B2, 4), (TMP, 8)):
        a.movrr0(T0, POS); a.movrr(r, T0); a.an(r, m)
    v = L("inv"); w = L("invd")
    a.jmp(v, cc="NZ")
    for r in range(INV, INV + 8): a.ld(r, 0)
    a.jmp(w); a.label(v)
    for r in range(INV, INV + 8): a.ld(r, 0xFF)
    a.label(w)
    a.ldw(0, DATA)                                                 # masks; the box at column pos
    a.movrr0(0x39, POS); a.ld(0x79, BG >> 8)                       # IY = board + pos: the box is rebuilt from
                                                                   # the board, not last frame's buffer
    a.movrr0(0x3A, POS); a.ld(0x7A, FB >> 8); a.sbw(2, 1)          # IZ = IY - 1 (stm pre-increments)
    a.ld(BANDS, M.NB)
    a.label("band")
    a.ld(RUNS, NC)
    a.label("run")
    a.ldm(TMP, TMP, ireg=0, bank1=True); a.an(TMP, 0xFF)           # kind: 0 = no glass in this run
    a.jmp("full", cc="NZ")
    a.andm0(C, ZERO); a.jmp("kd")
    a.label("full")
    a.ldm(C, C + 7, ireg=0, bank1=False)                           # C = U0
    a.an(B0, 0xFF); a.jmp("k0", cc="NZ"); a.andm0(C, ZERO)          # pos bit 0 clear: no carry
    a.label("k0")
    for bit, (o, n) in ((B1, ("o1", "n1")), (B2, ("o2", "n2"))):
        a.ldm(X, X + 7, ireg=0, bank1=True)
        a.an(bit, 0xFF); a.jmp(o, cc="NZ"); a.andm0(C, X); a.jmp(n)
        a.label(o); a.orm0(C, X); a.label(n)
    a.ldm(X, X + 7, ireg=0, bank1=True); a.xrm0(C, X); a.xrm0(C, INV)     # bit 3
    a.ldm(X, X + 7, ireg=0, bank1=True); a.andm0(C, X)                    # & A
    a.ldm(X, X + 7, ireg=0, bank1=True); a.xrm0(C, X)                     # ^ VB
    a.label("kd")
    a.an(B0, 0xFF); a.jmp("q1", cc="NZ")
    a.ldm(X, X + 7, ireg=0, bank1=True); a.adw(0, 8); a.jmp("q2")       # KD0
    a.label("q1"); a.adw(0, 8); a.ldm(X, X + 7, ireg=0, bank1=True)     # KD1
    a.label("q2"); a.orm0(C, X)
    a.ldm(MN, MN + 7, ireg=0, bank1=False)
    a.ldm(F, F + 7, ireg=1, bank1=True)
    a.andm(F, MN); a.orm(F, C); a.stm(F, F + 7, ireg=2, bank1=True)
    a.sb(RUNS, 1); a.jmp("run", cc="NZ")
    a.adw(1, 96 - M.BW); a.adw(2, 96 - M.BW)
    a.sb(BANDS, 1); a.jmp("band", cc="NZ")
    for bank in (0, 1):                                            # buffer -> LCD
        D.gfx_cmd(a, bank)
        a.ldw(0, FB + 384 * bank); a.ld(RUNS, 48)
        lp = L("lcd"); a.label(lp)
        a.ldm(X, X + 7, ireg=0, bank1=True); a.stlem(X, X + 7, DAT)
        a.sb(RUNS, 1); a.jmp(lp, cc="NZ")
    a.label("B")
    a.movrr0(0x38, POS); a.ld(0x78, DLY >> 8); a.ldm(0x5A, 0x5A, ireg=0, bank1=True)   # this pos's padding
    a.movrr0(0x38, POS); a.ld(0x78, (DLY >> 8) + 1); a.ldm(0x5B, 0x5B, ireg=0, bank1=True)
    a.label("dl"); a.sb(0x5B, 1); a.jmp("dl", cc="C", neg=True)
    a.sb(0x5A, 1); a.jmp("dl", cc="C", neg=True)
    if stop_after is not None:
        a.sb(0x5C, 1); a.jmp("go", cc="C", neg=True); a.sb(0x5D, 1); a.jmp("halt", cc="C")
        a.label("go")
    a.movrr0(T0, DIR); a.addrr(POS, T0)                            # roll, turning at the ends
    a.movrr0(T0, POS); a.movrr(TMP, T0); a.sb(TMP, M.NPOS - 1); a.jmp("e1", cc="NZ")
    a.ld(DIR, 0xFF)
    a.label("e1")
    a.an(POS, 0xFF); a.jmp("frame", cc="NZ")
    a.ld(DIR, 1); a.jmp("frame")
    a.label("halt"); a.jmp("halt")
    return a


def pos_of(n):
    n %= PERIOD_N
    return n if n <= M.NPOS - 1 else PERIOD_N - n


def build(stop_after=None, delays=None):
    mk = M.masks(); bg = M.background()
    dat = data(mk)
    assert DATA + len(dat) <= DLY, len(dat)
    a = emit(stop_after); code = a.assemble()
    dl = delays or [(0, 0)] * M.NPOS
    dtab = bytes(h for h, l in dl).ljust(256, b"\0") + bytes(l for h, l in dl)
    dst = os.path.join(ROOT, "out", "rom-roll"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    XR.place(rom1, [(BG, pack(bg)), (DATA, dat), (DLY, dtab), (CODE, code)])
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code), len(dat) + 768, (mk, bg)


def bench(labels, dst, n):
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    sc = os.path.join(ROOT, "out", "roll.txt")
    shot = os.path.join(ROOT, "out", f"roll{n}.pgm")
    open(sc, "w").write(f"wait 2500\npress AC\nwait {800 + n * 120}\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    return cyc, np.array(D.read_pgm(shot))


def durations():
    """{pos: unpadded cycles of a frame there} (emulator)."""
    labels, dst, *_ = build(stop_after=PERIOD_N + 1)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", BENCH_M=f"{labels['A']:04X}")
    sc = os.path.join(ROOT, "out", "roll.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait {1000 + PERIOD_N * 100}\n")
    err = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    m = np.diff([int(l.split()[1]) for l in err.splitlines() if l.startswith("MARK ")])
    out = {}
    for n in range(PERIOD_N): out[pos_of(n)] = max(out.get(pos_of(n), 0), int(m[n]))
    return out


def delays(dur):
    """Per pos (hi, lo): the delay loop runs (257 hi + lo + 1) x 20 cycles."""
    out = []
    for p in range(M.NPOS):
        n = max(0, round((PERIOD - dur[p]) / 20) - 1); hi, lo = divmod(n, 257)
        out.append((hi, min(lo, 255)))
    return out


def model(n, ctx):
    return M.frame(pos_of(n), *ctx)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gif", help="record the emulator's screen to this GIF")
    o = ap.parse_args()
    dur = durations()
    delay = delays(dur)
    print(f"unpadded frames {min(dur.values())}..{max(dur.values())} cycles "
          f"({910000 / max(dur.values()):.1f} fps at worst); padded to {FPS:.1f} fps")
    ok = True
    for n in (0, 1, 2, 7, 9, 15, 30, 48, 49, 60, 95, 97):
        labels, dst, cs, ds, ctx = build(stop_after=n, delays=delay)
        _, got = bench(labels, dst, n)
        diff = int((got != model(n, ctx)).sum()); ok &= diff == 0
        print(f"frame {n:3d} (pos {pos_of(n):2d}): pixel diffs {diff}")
    print(f"code {cs} bytes, data {ds} bytes (board 768 + masks), {PERIOD_N} frames a lap; all exact: {ok}")
    if o.gif:
        from PIL import Image
        labels, dst, *_ = build(delays=delay)
        rec = os.path.join(ROOT, "out", "roll-rec"); os.makedirs(rec, exist_ok=True)
        for f in glob.glob(os.path.join(rec, "*.pgm")): os.remove(f)
        ms = round(PERIOD / 910)
        sc = os.path.join(ROOT, "out", "roll-rec.txt")
        open(sc, "w").write(f"wait 2500\npress AC\nscale 1\nrecord {rec} {ms} {labels['B']:04X}\n"
                            f"wait {2 * PERIOD_N * ms + 1000}\nrecord off\n")
        subprocess.run([os.path.join(ROOT, "build/fxrun"), "-d", dst, sc], check=True)
        shots = [np.array(D.read_pgm(f)) for f in sorted(glob.glob(os.path.join(rec, "*.pgm")))]
        m0 = model(0, ctx)
        s0 = next(i for i, x in enumerate(shots) if (x != m0).sum() == 0 and i + PERIOD_N <= len(shots))
        loop = shots[s0:s0 + PERIOD_N]
        assert all((x != model(k, ctx)).sum() == 0 for k, x in enumerate(loop)), "recording missed or repeated a frame"
        ims = [Image.fromarray(np.where(x[:63, :95], 40, 200).astype(np.uint8))
               .resize((3 * 95, 3 * 63), Image.NEAREST) for x in loop]
        ims[0].save(o.gif, save_all=True, append_images=ims[1:], duration=ms, loop=0)
        print(f"recorded {len(ims)} frames -> {o.gif}")
