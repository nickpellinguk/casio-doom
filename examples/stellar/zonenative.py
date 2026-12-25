#!/usr/bin/env python3
"""Native (NM-320) real-time dungeon renderer: zoneint.py's integer model, run on the fx-7000G.

Built on the Doom renderer's routines (doom/native.py: LOG, EXP, MUL) and checked against the
model on the emulator, frame by frame.

    python3 examples/stellar/zonenative.py setup      # milestone checks
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools"), os.path.join(ROOT, "frak"), os.path.join(ROOT, "doom")]
import native as N                      # doom/native.py
from asm import Asm, CMD, DAT
from mac import ld16, mov16, add16, sub16, mov8, test8, neg8, L, S
import extrom
import zoneint as M

CODE = 0x1800
LOGM, EXPM = 0x0000, 0x0100             # (N.LOGM, N.EXPM: LOG and EXP read them there)
SINT = 0x0400                           # 1024 signed bytes
HTAB = 0x0300                           # heights, 2 bytes each
POSE = 0x8000                           # px, pz, a, eyh (2 bytes each) per frame
# RAM
CXT, CZT, ZXT, ZZT = 0x5000, 0x5060, 0x5100, 0x5160      # 30 x 3 bytes each
LDH = 0x5200                            # per height: log lo, hi, eye below, eye at
VARS = 0x5280
# bank-0 registers
PX, PZ, ANG, EYH = 0x30, 0x32, 0x34, 0x36
T1, KP = N.T1, N.KP


def neg16(a, r): N.neg16(a, r)
def isneg(a, r): N.isneg(a, r)


def emit_setup(a):
    """The frame's pose (bank-0 PX..EYH) -> the corner tables and the per-height logs."""
    # sines: sn = SIN[a], cs = SIN[a + 256]
    a.movrr(0x57, ANG + 1); a.an(0x57, 3); a.sb(0x57, (-(SINT >> 8)) & 0xFF); a.movrr0(0x1D, 0x57)
    a.movrr(0x78, 0x1D); a.movrr(0x57, ANG); a.movrr0(0x38, 0x57)
    a.ldm(0x60, 0x60, ireg=0, bank1=True)                                # $60 = sn
    a.movrr(0x57, ANG + 1); a.sb(0x57, 0xFF); a.an(0x57, 3); a.sb(0x57, (-(SINT >> 8)) & 0xFF); a.movrr0(0x1D, 0x57)
    a.movrr(0x78, 0x1D); a.movrr(0x57, ANG); a.movrr0(0x38, 0x57)
    a.ldm(0x61, 0x61, ireg=0, bank1=True)                                # $61 = cs
    a.ld(0x62, 0); a.movrr0(0x1D, 0x60); a.subrr(0x62, 0x1D)            # $62 = -sn
    for base, p, k in ((CXT, PX, 0x61), (CZT, PZ, 0x62), (ZXT, PX, 0x60), (ZZT, PZ, 0x61)):
        mov16(a, T1, p); a.movrr0(KP, k); a.cal("MUL")
        a.ld0(0x00, 0); a.movrr0(0x01, k); a.ld0(0x02, 0)
        sx = L("sx"); a.movrr(0x57, 0x01); a.an(0x57, 0x80); a.jmp(sx, cc="NZ", neg=True); a.ld0(0x02, 0xFF)
        a.label(sx)
        a.ldw(2, base - 1); a.ld(0x5E, 30)
        lp = L("tb"); a.label(lp)
        for r in range(3): a.st_inc(0x50 + r, 2)
        a.addm(0x50, 0x00, 3); a.sb(0x5E, 1); a.jmp(lp, cc="NZ")
    # per height: d = eye - h; [log |d| (lo, hi), d < 0, d == 0]
    a.ld(0x63, len(M.HEIGHTS)); a.ldw(1, HTAB); a.ldw(2, LDH - 1)
    a.label("ldh")
    a.ldm(0x08, 0x09, ireg=1, bank1=False)                                 # h
    mov16(a, 0x00, EYH); sub16(a, 0x00, 0x08)
    a.ld(0x64, 0); a.ld(0x65, 0)
    pz_ = L("lp"); isneg(a, 0x00); a.jmp(pz_, cc="NZ", neg=True); a.ld(0x64, 1); neg16(a, 0x00)
    a.label(pz_)
    nz_ = L("ln"); test8(a, 0x00); a.jmp(nz_, cc="NZ"); test8(a, 0x01); a.jmp(nz_, cc="NZ"); a.ld(0x65, 1)
    a.label(nz_)
    a.cal("LOG")
    a.movrr(0x48, 0x02); a.movrr(0x49, 0x03)
    for r in (0x48, 0x49, 0x64, 0x65): a.st_inc(r, 2)
    a.sb(0x63, 1); a.jmp("ldh", cc="NZ")


def emit_subs(a):
    N.emit_log(a); N.emit_exp(a); N.emit_mul(a)


def rom_tables(labels):
    sin = bytes(v & 0xFF for v in M.SIN)
    ht = b"".join(bytes([h & 0xFF, (h >> 8) & 0xFF]) for h in M.HEIGHTS)
    return [(LOGM, bytes(M.LOGM)), (EXPM, bytes(v - 256 for v in M.EXPM)), (SINT, sin), (HTAB, ht)] + \
        N.log_tables(labels) + N.exp_tables(labels)


def make_rom(blobs, name):
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, blobs)
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst


def pose_bytes(poses):
    out = bytearray()
    for p in poses:
        for v in p: out += bytes([v & 0xFF, (v >> 8) & 0xFF])
    return bytes(out)


def test_setup():
    import random
    rng = random.Random(3); ok = True
    for t in [0.0, 0.13, 0.4, 0.77] + [rng.random() for _ in range(4)]:
        pose = M.pose(t)
        a = Asm(CODE); a.pst("IE", 0)
        a.label("A")
        a.ldw(1, POSE); a.ldm(PX, EYH + 1, ireg=1, bank1=False)
        emit_setup(a)
        a.label("B"); a.jmp("B")
        emit_subs(a); code = a.assemble()
        dst = make_rom([(CODE, code), (POSE, pose_bytes([pose]))] + rom_tables(a.labels), "rom-zonetest")
        cyc, ram = N.run(dst, a.labels, ram=(CXT, 0x200 + 4 * len(M.HEIGHTS)))
        tabs = M.frame_tables(*pose[:3])
        want = bytearray(0x1C0)
        for base, t_ in zip((CXT, CZT, ZXT, ZZT), tabs):
            for e, v in enumerate(t_):
                o = base - CXT + 3 * e; want[o:o + 3] = bytes([(v >> s_) & 0xFF for s_ in (0, 8, 16)])
        got = bytes(ram[:0x1C0])
        bad_t = sum(got[o] != want[o] for base in (CXT, CZT, ZXT, ZZT) for o in range(base - CXT, base - CXT + 90))
        bad_h = 0
        for k, h in enumerate(M.HEIGHTS):
            d = pose[3] - h; Lv = M.LOG(abs(d))
            w = [Lv & 0xFF, Lv >> 8, int(d < 0), int(d == 0)]
            if ram[0x200 + 4 * k:0x204 + 4 * k] != w: bad_h += 1
        ok &= bad_t == 0 and bad_h == 0
        print(f"pose {pose}: {cyc} cycles; table bytes wrong {bad_t}, heights wrong {bad_h}")
    print("setup exact:", ok)


if __name__ == "__main__" and sys.argv[1:] == ["setup"]:
    test_setup()
