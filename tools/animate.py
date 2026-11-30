#!/usr/bin/env python3
"""Walking-corridor animation on the fx-7000G, native code.

Ceiling band 0 (static) is blitted once. Each of N precomputed frames stores
only the dynamic region (bank0 rows 8-31 + all of bank1 = 672 bytes). The
native loop streams a frame, waits, advances, and loops forever.

Memory layout in rom1:
  code      @ $38F7
  band0     @ $0000  (96 bytes, static ceiling, data space)
  frames    @ $0060  (N * 672 bytes)
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm, CMD, DAT
import precompute

CODE = 0x38F7
BAND0 = 0x0000
FRAMES = 0x0060
HOOK_OFF = 0x7138
# The scene is exactly periodic every 10 degrees, so one period loops forever.
N = 6                       # frames over the 10-degree period (~1.67 deg/step)
PERIOD = 10.0
DELAY_OUTER = 12            # tuned to ~12 fps (see measurement below)

# register allocation
PTR = 0                     # index reg I0 = data pointer
DATA = (0x48, 0x4F)        # 8 regs streamed to LCD
BLITCTR = 0x47             # inner blit counter
FRAMECTR = 0x46            # frames remaining
DLYO, DLYI = 0x50, 0x51    # delay outer/inner


def gfx_cmd(a, bank, index):
    """Issue Graphic Output: bank, logicop=copy, start nibble index (0..767)."""
    p1 = (0x4 << 1) | (bank & 1)
    n3 = index & 0xF
    n4 = (index % 192) >> 4
    n5 = index // 192
    a.ld(0x40, 0x02 | (p1 << 4))        # nibbles $2, p1
    a.ld(0x41, n3 | (n4 << 4))          # nibbles n3, n4
    a.ld(0x42, n5)                      # nibble n5 (+ harmless 0)
    a.stlem(0x40, 0x42, CMD)


def blit(a, nbytes, tag):
    """Stream nbytes from (I0)+ to the LCD (must be a multiple of 8)."""
    assert nbytes % 8 == 0
    a.ld(BLITCTR, nbytes // 8)
    a.label(tag)
    a.ldm(DATA[0], DATA[1], ireg=PTR)
    a.stlem(DATA[0], DATA[1], DAT)
    a.sb(BLITCTR, 1)
    a.jmp(tag, cc="NZ")


def delay(a, outer, tag):
    a.ld(DLYO, outer)
    a.label(tag + "o")
    a.ld(DLYI, 0xFF)
    a.label(tag + "i")
    a.sb(DLYI, 1)
    a.jmp(tag + "i", cc="NZ")
    a.sb(DLYO, 1)
    a.jmp(tag + "o", cc="NZ")


def build_stub():
    a = Asm(CODE)
    a.pst("IE", 0x00)
    a.pst("IF", 0x01)
    a.ld(0x40, 0x14)                    # visibility on
    a.stlem(0x40, 0x40, CMD)
    # static ceiling band 0, once
    a.ldw(PTR, BAND0)
    gfx_cmd(a, 0, 0)
    blit(a, precompute.STATIC_BYTES, "cb")
    # animation loop
    a.label("restart")
    a.ldw(PTR, FRAMES)
    a.ld(FRAMECTR, N)
    a.label("frame")
    gfx_cmd(a, 0, 192)                  # bank0 dynamic part (rows 8..31)
    blit(a, 288, "d0")                  # 576 nibbles
    gfx_cmd(a, 1, 0)                    # bank1 (rows 32..63)
    blit(a, 384, "d1")                  # 768 nibbles
    delay(a, DELAY_OUTER, "dl")
    a.sb(FRAMECTR, 1)
    a.jmp("frame", cc="NZ")
    a.jmp("restart")
    return a.assemble()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.join(here, os.pardir)
    dst = os.path.join(root, "out", "rom-animate")
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(root, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(root, "rom", f), "rb").read())

    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    stub = build_stub()
    assert CODE + len(stub) <= 0x3FFF, "code overruns free block"

    band0 = precompute.static_band0(0.0)
    blob = bytearray()
    for k in range(N):
        blob += precompute.frame_dynamic(k * PERIOD / N)
    assert FRAMES + len(blob) <= 0x3000, f"frame data overruns data block: {len(blob)}"

    rom1[CODE:CODE + len(stub)] = stub
    rom1[BAND0:BAND0 + len(band0)] = band0
    rom1[FRAMES:FRAMES + len(blob)] = blob
    rom1[HOOK_OFF:HOOK_OFF + 3] = bytes([0x70, (CODE >> 8) & 0xFF, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    print(f"stub {len(stub)} B @ ${CODE:04X}; band0 {len(band0)} B @ ${BAND0:04X}; "
          f"{N} frames {len(blob)} B @ ${FRAMES:04X} -> {dst}")


if __name__ == "__main__":
    main()
