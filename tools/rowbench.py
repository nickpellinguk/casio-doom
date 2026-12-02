#!/usr/bin/env python3
"""Floor by row patterns, native costs (fxbench).
Row step: 13 pattern bytes (stored rightmost byte first, so the row is a little-endian bit string)
fetched at a byte offset with two ldm_ro, shifted k bits with BIUM + ROUM, stored with two stm.
Block step: 8 row bytes gathered with ld_ro (rows 16 bytes apart), 64-rotate transpose,
ANDed into 8 bitmap bytes with ldm / andm0 / stm."""
import os, sys, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm
import bench as B
from tbench import rou, rod, ary

bium = lambda a, f, l: ary(a, 0xF4, f, l, 1)
roum = lambda a, f, l: ary(a, 0xE7, f, l, 0)
PAT = 0x0100                       # pattern bytes (rom1 data region)
RMB = 0x5A00                       # row-major masks, 16 bytes a row
BMP = 0x4C00

def rom_bytes(n):
    return open(os.path.join(B.ROOT, "rom", "rom1.bin"), "rb").read()[PAT:PAT + n]   # (as placed: offset == cpu adr)

def row(a, k, boff=3):
    """One row: inputs as a row record would give them; k = bit shift, boff = byte offset."""
    a.ld0(0x00, boff); a.ld0(0x08, boff + 8)                          # (2 bytes of a row record)
    a.ld0(0x38, PAT & 0xFF); a.ld(0x78, PAT >> 8)
    a.ldm_ro(0x50, 0x00, 8); a.ldm_ro(0x58, 0x08, 5)
    a.ld(0x5D, k); a.an(0x5D, 0xFF); a.jmp(f"z{k}", cc="NZ", neg=True)
    a.label(f"s{k}"); bium(a, 0x50, 0x57); roum(a, 0x58, 0x5C); a.sb(0x5D, 1); a.jmp(f"s{k}", cc="NZ")
    a.label(f"z{k}")
    a.ld0(0x3A, (RMB - 1) & 0xFF); a.ld(0x7A, (RMB - 1) >> 8)
    a.stm(0x50, 0x57, ireg=2); a.stm(0x58, 0x5B, ireg=2)

def blocks(a, n=12):
    """One band: n blocks of 8 rows."""
    for r in range(8): a.ld0(r, 16 * r)
    a.ld0(0x38, 0xFF); a.ld(0x78, RMB >> 8)
    a.ld0(0x39, 1); a.ld(0x79, BMP >> 8); a.ld0(0x3A, 0); a.ld(0x7A, BMP >> 8)
    a.ld(0x6E, n)
    a.label("bk")
    a.ad(0x38, 1)
    for r in range(8): a.ld_ro(0x48 + r, r)
    for r in range(8):
        for x in range(7, -1, -1): rod(a, 0x48 + r); rou(a, 0x50 + x)
    a.ldm(0x08, 0x0F, ireg=1, bank1=False); a.andm0(0x08, 0x50, 8); a.stm(0x08, 0x0F, ireg=2, bank1=False)
    a.sb(0x6E, 1); a.jmp("bk", cc="NZ")

def bench(body, regs=None):
    def build(a):
        a.pst("IE", 0); a.label("A"); body(a); a.label("B"); a.jmp("B")
    return B.run(build, regs=regs)

if __name__ == "__main__":
    src = rom_bytes(32)
    for k in range(8):
        cyc, rd = bench(lambda a: row(a, k), regs=list(range(0x50, 0x5D)))
        v = int.from_bytes(src[3:16], "little"); want = ((v << k) & (1 << 104) - 1).to_bytes(13, "little")
        got = bytes(rd[0x50 + i] for i in range(13))
        print(f"row, shift {k}: {cyc:5} cycles  exact={got == want}")
    print(f"band of 12 blocks: {bench(lambda a: blocks(a))} cycles")
