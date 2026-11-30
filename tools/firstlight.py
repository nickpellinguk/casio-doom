#!/usr/bin/env python3
"""First light: inject a screen-fill stub into rom1 and hook the idle loop.

- Stub placed at CPU $38F7 (rom1 offset $38F7, in the code-reachable range).
- Hook: overwrite the idle spin-loop instruction at CPU $B138 (rom1 off $7138)
  with JMP $38F7.
- Stub fills LCD bank 0 (left half) solid black via Graphic Output, then spins
  forever so nothing redraws over it before the screenshot.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm, CMD, DAT

STUB_CPU = 0x38F7          # also the rom1 file offset (addr < $4000)
HOOK_OFF = 0x7138          # rom1 offset of CPU $B138 instruction

CMD_REGS = (0x40, 0x44)    # 5 regs hold command nibbles 2,8,0,0,0
DATA_REGS = (0x48, 0x4F)   # 8 regs hold $FF (pixel data)
COUNTER = 0x47             # loop counter reg (free, outside the two groups)


def build_stub():
    # NOTE: STLEM sends low,high nibble of EACH register (2 nibbles/reg), so
    # command nibble streams are packed two-per-register, low nibble first.
    a = Asm(STUB_CPU)
    # disable interrupts so the LCD-timer ISR can't clobber our display state
    a.pst("IE", 0x00)
    # power the LCD (EN1 -> VDD2) in case we froze before firmware did
    a.pst("IF", 0x01)
    # LCD Visibility ON: nibbles $4,$1  -> one register $14
    a.ld(0x40, 0x14)
    a.stlem(0x40, 0x40, CMD)
    # Graphic Output: nibbles $2,$8,$0,$0,$0 (bank0, logicop=copy, index=0)
    # packed low-first into 3 regs: $82,$00,$00  (sends $2,$8,$0,$0,$0,$0)
    a.ld(0x40, 0x82)
    a.ld(0x41, 0x00)
    a.ld(0x42, 0x00)
    a.stlem(0x40, 0x42, CMD)
    # data registers = 0xFF -> black nibbles
    for r in range(DATA_REGS[0], DATA_REGS[1] + 1):
        a.ld(r, 0xFF)
    # 48 * 16 nibbles = 768 nibbles = all of bank 0
    a.ld(COUNTER, 48)
    a.label("loop")
    a.stlem(DATA_REGS[0], DATA_REGS[1], DAT)
    a.sb(COUNTER, 1)
    a.jmp("loop", cc="NZ")
    a.label("hang")
    a.jmp("hang")
    return a.assemble()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.join(here, os.pardir)
    src_rom = os.path.join(root, "rom")
    dst_rom = os.path.join(root, "out", "rom-firstlight")
    os.makedirs(dst_rom, exist_ok=True)
    for f in os.listdir(src_rom):
        data = open(os.path.join(src_rom, f), "rb").read()
        open(os.path.join(dst_rom, f), "wb").write(data)

    rom1 = bytearray(open(os.path.join(dst_rom, "rom1.bin"), "rb").read())
    stub = build_stub()
    print(f"stub {len(stub)} bytes at $38F7:", " ".join(f"{b:02X}" for b in stub))
    rom1[STUB_CPU:STUB_CPU + len(stub)] = stub
    # hook: JMP $38F7  (70 38 F7)  over the 3-byte instr at CPU $B138
    rom1[HOOK_OFF:HOOK_OFF + 3] = bytes([0x70, 0x38, 0xF7])
    open(os.path.join(dst_rom, "rom1.bin"), "wb").write(rom1)
    print(f"patched rom1 -> {dst_rom}")


if __name__ == "__main__":
    main()
