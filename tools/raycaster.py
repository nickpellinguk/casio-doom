#!/usr/bin/env python3
"""Draw a precomputed corridor frame on the fx-7000G with native code.

Blitter at CPU $38F7 streams a 768-byte frame (2 banks) from rom1 data at
$3A00 to the HD44352 via LDM (ROM->regs) + STLEM (regs->LCD). Hooks the idle
loop at $B138. 100% external-ROM mod.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm, CMD, DAT
import precompute

CODE = 0x38F7
FRAME = 0x3A00
HOOK_OFF = 0x7138
CTR = 0x47


def graphic_cmd(a, bank):
    # nibbles $2,(logicop4<<1)|bank,0,0,0 packed low-first into 3 regs
    p1 = (0x4 << 1) | (bank & 1)        # $8 bank0, $9 bank1
    a.ld(0x40, 0x02 | (p1 << 4))        # low=$2, high=p1
    a.ld(0x41, 0x00)
    a.ld(0x42, 0x00)
    a.stlem(0x40, 0x42, CMD)


def blit_bank(a, tag):
    a.ld(CTR, 48)                       # 48 * 8 bytes = 384 bytes = one bank
    a.label(tag)
    a.ldm(0x48, 0x4F, ireg=0)           # load 8 bytes from (I0)+
    a.stlem(0x48, 0x4F, DAT)            # send 16 nibbles
    a.sb(CTR, 1)
    a.jmp(tag, cc="NZ")


def build_stub():
    a = Asm(CODE)
    a.pst("IE", 0x00)                   # interrupts off
    a.pst("IF", 0x01)                   # LCD power
    a.ld(0x40, 0x14)                    # visibility on: nibbles $4,$1
    a.stlem(0x40, 0x40, CMD)
    a.ldw(0, FRAME)                     # I0 = frame data pointer
    graphic_cmd(a, 0)
    blit_bank(a, "b0")
    graphic_cmd(a, 1)
    blit_bank(a, "b1")
    a.label("hang")
    a.jmp("hang")
    return a.assemble()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.join(here, os.pardir)
    dst = os.path.join(root, "out", "rom-raycaster")
    os.makedirs(dst, exist_ok=True)
    src = os.path.join(root, "rom")
    for f in os.listdir(src):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(src, f), "rb").read())

    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    stub = build_stub()
    frame = precompute.frame_bytes(float(sys.argv[1]) if len(sys.argv) > 1 else 0.0)
    assert CODE + len(stub) <= FRAME, f"code overruns frame area: {len(stub)} bytes"
    rom1[CODE:CODE + len(stub)] = stub
    rom1[FRAME:FRAME + len(frame)] = frame
    rom1[HOOK_OFF:HOOK_OFF + 3] = bytes([0x70, (CODE >> 8) & 0xFF, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    print(f"stub {len(stub)} bytes @ ${CODE:04X}, frame {len(frame)} bytes @ ${FRAME:04X}")
    print(f"patched -> {dst}")


if __name__ == "__main__":
    main()
