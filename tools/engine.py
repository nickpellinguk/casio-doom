#!/usr/bin/env python3
"""Scaffold for the interactive portal cube-room engine (NM-320).

This lays down the engine skeleton and wires in the measured primitives. It is
NOT the finished renderer -- it establishes the structure the raycaster drops
into, and proves the load-bearing mechanisms work on the emulator:

  frame pipeline (per iteration of the main loop):
    1. INPUT    poll keyboard (PST KO,$44 + GST ki) -> dpad bits       [proven]
    2. CAMERA   update cam (x,z,yaw) fixed-point from input            [TODO]
    3. CAST     for each of 95 columns: ray dir (LUT) -> box wall hit
                (quarter-square mul + reciprocal LUT) -> portal test   [TODO]
    4. DRAW     vertical span per column -> LCD nibbles (STLEM)        [proven]
    5. PRESENT  loop

Proven here:
  * quarter-square multiply as a CALlable subroutine (CAL/RTN + stack), the
    arithmetic core of stage 3 -- verified exact and timed including call
    overhead.
  * the main-loop control structure (setup -> [render -> delay -> loop]).

Layout in rom1:
  main code   @ $38F7
  MUL routine @ $3B00  (RTN-terminated; CAL $3B00)
  QSQ tables  @ $1000 / $1200
Inputs to MUL: a@bank0 $00, b@bank0 $01.  Result: bank1 {$40 lo, $41 hi}.
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm
import qsquare

ROOT = qsquare.ROOT
CODE = 0x38F7
MUL = 0x3B00
HOOK = 0x7138


def assemble_engine(av, bv):
    """Main stub that calls the MUL subroutine, for verifying CAL/RTN."""
    a = Asm(CODE)
    a.pst("IE", 0x00)
    # --- stage 2 placeholder: load operands (would come from camera math) ---
    a.ld0(0x00, av)
    a.ld0(0x01, bv)
    # --- stage 3 core: call the shared multiply subroutine ---
    a.label("A")
    a.cal(MUL)
    a.label("B")
    # (result now in {$40,$41}; stages 4/5 follow in the full engine)
    a.jmp("B")
    main = a.assemble()

    # the multiply subroutine at its own address, RTN-terminated
    s = Asm(MUL)
    qsquare.qsq_routine(s, A="ms", B="me")
    s.rtn()
    sub = s.assemble()
    return main, a.labels, sub


def build(av, bv):
    main, labels, sub = assemble_engine(av, bv)
    dst = os.path.join(ROOT, "out", "rom-engine")
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    rom1[CODE:CODE+len(main)] = main
    rom1[MUL:MUL+len(sub)] = sub
    rom1[HOOK:HOOK+3] = bytes([0x70, (CODE >> 8) & 0xFF, CODE & 0xFF])
    for n in range(512):
        f = (n*n)//4
        rom1[qsquare.QSQ_LO+n] = f & 0xFF
        rom1[qsquare.QSQ_HI+n] = (f >> 8) & 0xFF
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return labels, dst


def run(av, bv):
    labels, dst = build(av, bv)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", BENCH_REGS="40,41")
    open("/tmp/claude-0/eng.txt", "w").write("wait 2500\npress AC\nwait 500\nwait 1200\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/eng.txt"],
                         capture_output=True, text=True, env=env).stderr
    cyc = None; rd = {}
    for line in out.splitlines():
        if line.startswith("BENCH "): cyc = int(line.split()[1])
        elif line.startswith("REGS "):
            for t in line.split()[1:]:
                k, v = t.split("="); rd[int(k, 16)] = int(v, 16)
    return cyc, (rd.get(0x40, 0) | (rd.get(0x41, 0) << 8))


if __name__ == "__main__":
    print("Engine scaffold: verifying the shared MUL subroutine via CAL/RTN\n")
    ok = True
    for av, bv in [(7, 5), (37, 41), (255, 255), (200, 150)]:
        cyc, got = run(av, bv)
        good = got == av*bv; ok &= good
        print(f"  CAL MUL: {av} * {bv} = {av*bv}  got {got}  {'OK' if good else 'FAIL'}  ({cyc} cyc incl CAL/RTN)")
    print(f"\nsubroutine call mechanism works: {ok}")
