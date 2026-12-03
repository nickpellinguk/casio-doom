#!/usr/bin/env python3
"""Unit costs of the edge-flag teapot's front end on the NM-320 (fxbench), before writing it all.

1. Table build: per frame, T[q] = q*m for every quantised coordinate q of one axis, as 16-bit
   values in a low-byte page and a high-byte page (so a vertex looks a term up by its byte).
2. Vertex transform: one ring vertex (x and z terms from two tables, plus the ring's centre), for
   both screen coordinates, into a 4-byte ring-buffer slot.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
from asm import Asm
import bench as B

T = 0x4C                                   # RAM table pages $4C.. (lo, hi pairs)


def build_table(a, n=256):
    """T[q] = T[q-1] + m for q = 0..n-1: m in bank0 $00,$01, value in bank1 $50,$51."""
    a.ld(0x50, 0); a.ld(0x51, 0); a.ld0(0x00, 0x37); a.ld0(0x01, 0x02)
    a.ldw(1, T*256 - 1); a.ldw(2, (T + 1)*256 - 1); a.ld(0x5E, n//8)
    a.label("tb")
    for _ in range(8):
        a.st_inc(0x50, 1); a.st_inc(0x51, 2); a.addm(0x50, 0x00, 2)
    a.sb(0x5E, 1); a.jmp("tb", cc="NZ")


def transform(a, n=24):
    """n vertices: offsets qx, qz in bank0 $08, $09 (as an ldm of ring data leaves them); ring centre
    in bank0 $10..$13 (sx, sy); per vertex sx = C + Tx[qx] + Tz[qz], sy likewise; stored 4 bytes."""
    a.ld0(0x38, 0); a.ldw(2, 0x5A00 - 1); a.ld(0x5E, n)
    a.ld0(0x08, 17); a.ld0(0x09, 90)
    a.label("vx")
    for c, (d, cc, t) in enumerate(((0x50, 0x10, 0x18), (0x52, 0x12, 0x1A))):
        tx, tz = T + 4*c, T + 2 + 4*c                       # pages: Tx lo/hi, Tz lo/hi (per coord)
        a.ld(0x78, tx); a.ld_ro(d, 0x08); a.ld(0x78, tx + 1); a.ld_ro(d + 1, 0x08)
        a.addm(d, cc, 2)                                    # + ring centre
        a.ld(0x78, tz); a.ld_ro(0x56, 0x09); a.ld(0x78, tz + 1); a.ld_ro(0x57, 0x09)
        a.movrr0(t, 0x56); a.movrr0(t + 1, 0x57); a.addm(d, t, 2)
    a.stm(0x50, 0x53, ireg=2)
    a.sb(0x5E, 1); a.jmp("vx", cc="NZ")


def bench(body):
    def build(a):
        a.pst("IE", 0); a.label("A"); body(a); a.label("B"); a.jmp("B")
    return B.run(build)


if __name__ == "__main__":
    c0, c1 = bench(lambda a: build_table(a, 8)), bench(lambda a: build_table(a, 256))
    print(f"table build: {(c1 - c0)/248:.1f} cycles per entry")
    v0, v1 = bench(lambda a: transform(a, 2)), bench(lambda a: transform(a, 50))
    print(f"vertex transform (2 terms + centre, both coordinates, stored): {(v1 - v0)/48:.1f} cycles per vertex")
