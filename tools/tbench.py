#!/usr/bin/env python3
"""Benchmark 8x8 bit transposes (floor option A) natively on fxbench, and check each result.
Rows (bit 7 = leftmost x) in bank-1 $48-$4F; columns (bit k = row k) out in bank-1 $50-$57."""
import os, sys, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm, reg1
import bench as B

def one(a, op0, reg, hi):                       # single-register unary/rotate, table half by bit 7
    for b in range(256):
        if reg1(b) == (reg & 0x3F) and (b >> 7) == hi: a.buf += bytes([op0, b]); return
    raise ValueError

def ary(a, op0, first, last, hi):               # bank-1 array, direct form
    x = (first & 7) | (hi << 7); y = ((first >> 3) & 7) | ((last & 7) << 5)
    a.buf += bytes([op0, x, y])

rou = lambda a, r: one(a, 0xE6, r, 0)           # rotate left through carry
rod = lambda a, r: one(a, 0xF6, r, 0)           # rotate right through carry
biu = lambda a, r: one(a, 0xE4, r, 1)           # shift left, carry in 0
swp = lambda a, r: one(a, 0xE0, r, 1)           # nibble swap
bium = lambda a, f, l: ary(a, 0xF4, f, l, 1)    # multi-byte shift left (carry chained)
roum = lambda a, f, l: ary(a, 0xE7, f, l, 0)

ROWS = [random.Random(s).randrange(256) for s in range(8)]
def want():
    return [sum(((ROWS[r] >> (7 - x)) & 1) << r for r in range(8)) for x in range(8)]

def setup(a):
    a.pst("IE", 0)
    for i, v in enumerate(ROWS): a.ld(0x48 + i, v)
    for i in range(8): a.ld(0x50 + i, 0)

def v_rot(a):                                   # 64 x (rod row ; rou col)
    for r in range(7, -1, -1):
        for x in range(7, -1, -1): rod(a, 0x48 + r); rou(a, 0x50 + x)

def v_rot_skip(a, zero_rows=4):                 # v_rot but a zero row byte is just 8 rou (carry 0)
    for r in range(7, -1, -1):
        if r < zero_rows:
            a.clc()
            for x in range(7, -1, -1): biu(a, 0x50 + x)
        else:
            for x in range(7, -1, -1): rod(a, 0x48 + r); rou(a, 0x50 + x)

def run(name, body, check=True):
    def build(a):
        setup(a); a.label("A"); body(a); a.label("B"); a.jmp("B")
    cyc, rd = B.run(build, regs=list(range(0x50, 0x58)))
    got = [rd[0x50 + x] for x in range(8)]
    ok = got == want() if check else "-"
    print(f"{name:28} {cyc:6} cycles  exact={ok}")
    return cyc

if __name__ == "__main__":
    # unit costs
    for nm, f in [("rou", lambda a: rou(a, 0x50)), ("rod", lambda a: rod(a, 0x48)), ("biu", lambda a: biu(a, 0x50)),
                  ("swp", lambda a: swp(a, 0x50)), ("bium 8", lambda a: bium(a, 0x50, 0x57)), ("orm 8", lambda a: a.orm(0x50, 0x08, 8)),
                  ("orrr", lambda a: a.orrr(0x50, 0x08)), ("an", lambda a: a.an(0x50, 0x0F))]:
        c = run(f"10x {nm}", lambda a, f=f: [f(a) for _ in range(10)], check=False)
    run("rod/rou x64", v_rot)
    run("rod/rou, 4 zero rows (biu)", v_rot_skip, check=False)
