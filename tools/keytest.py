#!/usr/bin/env python3
"""Verify native keyboard polling on the emulator.

All four arrow keys sit on strobe KO3 ($44): left=$08 right=$10 up=$20 down=$40
(KI bits, src/keyboard.pas). The stub strobes KO3, reads ki, and latches each
direction into its own register ($40 left, $41 right, $42 up, $43 down). We then
press some arrows mid-run and read the latches back to confirm the poll works.
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
CODE = 0x38F7
HOOK = 0x7138
LATCH = {0x08: 0x40, 0x10: 0x41, 0x20: 0x42, 0x40: 0x43}   # KI bit -> latch reg


def build():
    a = Asm(CODE)
    a.pst("IE", 0x00)
    for r in LATCH.values():
        a.ld(r, 0x00)                       # clear latches
    a.label("A")
    a.pst("KO", 0x44)                        # strobe the arrow row (KO3)
    for i, (bit, reg) in enumerate(LATCH.items()):
        a.gst_ki(0x45)                       # $45 = ki
        a.an(0x45, bit)                      # isolate this arrow's bit (sets NZ)
        a.jmp(f"n{i}", cc="NZ", neg=True)    # not pressed -> skip
        a.ld(reg, 0xFF)                      # pressed -> latch it
        a.label(f"n{i}")
    a.label("B")
    a.jmp("A")
    return a


def run(presses):
    a = build()
    stub = a.assemble()
    dst = os.path.join(ROOT, "out", "rom-keytest")
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    rom1[CODE:CODE+len(stub)] = stub
    rom1[HOOK:HOOK+3] = bytes([0x70, (CODE >> 8) & 0xFF, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)

    sc = "wait 2500\npress AC\nwait 900\n"
    for k in presses:
        sc += f"press {k}\nwait 200\n"
    sc += "wait 300\n"
    open("/tmp/claude-0/key.txt", "w").write(sc)
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}",
               BENCH_REGS="40,41,42,43")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/key.txt"],
                         capture_output=True, text=True, env=env).stderr
    rd = {}
    for line in out.splitlines():
        if line.startswith("REGS "):
            for t in line.split()[1:]:
                kk, v = t.split("="); rd[int(kk, 16)] = int(v, 16)
    return rd


if __name__ == "__main__":
    names = [("none", []), ("UP", ["UP"]), ("RIGHT+DOWN", ["RIGHT", "DOWN"]),
             ("all four", ["LEFT", "RIGHT", "UP", "DOWN"])]
    for label, keys in names:
        rd = run(keys)
        got = [d for d, r in (("L", 0x40), ("R", 0x41), ("U", 0x42), ("D", 0x43)) if rd.get(r)]
        print(f"pressed {label:12s} -> latched: {got}")
