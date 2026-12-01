#!/usr/bin/env python3
"""Measure real NM-320 instruction costs on the emulator (external ROM).

Assembles tight loops of known instructions, injects them, and uses fxbench to
report cycles between two labels. Isolates per-instruction cost by differencing
loops that differ by a known instruction count.
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
CODE = 0x38F7
HOOK = 0x7138
DATA = 0x0100            # valid rom1 data region for loads

def run(build_fn, regs=None):
    a = Asm(CODE)
    build_fn(a)
    stub = a.assemble()
    dst = os.path.join(ROOT, "out", "rom-bench")
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    rom1[CODE:CODE+len(stub)] = stub
    rom1[HOOK:HOOK+3] = bytes([0x70, (CODE>>8)&0xFF, CODE&0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}")
    if regs:
        env["BENCH_REGS"] = ",".join(f"{r:02X}" for r in regs)
    sc = "wait 2500\npress AC\nwait 500\nwait 1500\n"
    open("/tmp/claude-0/bench.txt", "w").write(sc)
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/bench.txt"],
                         capture_output=True, text=True, env=env).stderr
    cyc = None; rd = {}
    for line in out.splitlines():
        if line.startswith("BENCH "):
            cyc = int(line.split()[1])
        elif line.startswith("REGS "):
            for tok in line.split()[1:]:
                k, v = tok.split("="); rd[int(k, 16)] = int(v, 16)
    return (cyc, rd) if regs else cyc

K = 200

def loop(a, body):
    a.pst("IE", 0x00)
    a.ld(0x40, K)           # counter
    a.label("A")
    body(a)
    a.sb(0x40, 1)
    a.jmp("A", cc="NZ")
    a.label("B")
    a.jmp("B")

def regimm(n):
    def b(a):
        for _ in range(n): a.ld(0x41, 0x00)   # LD reg,imm (RegIm8 class, bank 1)
    return lambda a: loop(a, b)

def ldmloop(n):
    def b(a):
        a.ldw(0, DATA)
        for _ in range(n): a.ldm(0x48, 0x49, ireg=0)   # 16-bit load, advance I0
    return lambda a: loop(a, b)

if __name__ == "__main__":
    # reg-imm: differ by 10 instrs/iter
    c0 = run(regimm(0)); c10 = run(regimm(10))
    per_regimm = (c10 - c0) / (10 * K)
    print(f"reg-imm op (AD reg,imm):   {per_regimm:.1f} cyc  (loop overhead {c0/K:.1f} cyc/iter: SB+JMP)")
    # LDM 16-bit load: differ by 8 LDMs/iter (plus one LDW both have)
    d0 = run(ldmloop(0)); d8 = run(ldmloop(8))
    per_ldm = (d8 - d0) / (8 * K)
    print(f"LDM 16-bit load (2 regs):  {per_ldm:.1f} cyc")
    print(f"\n(SB+JMP loop control = {c0/K:.1f} cyc/iter)")
