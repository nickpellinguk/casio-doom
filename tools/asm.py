#!/usr/bin/env python3
"""Tiny NM-320 assembler (byte-serial / external-ROM mode).

Only the instruction subset needed for the raycaster experiment. Each encoding
is self-checked by replicating the emulator's operand decoders (Reg1/Rl1/Im6,
regbank) from exec.pas, so a wrong byte is caught here rather than on silicon.

Instruction stream is byte-packed (1-3 bytes), matching how the CPU fetches
opcodes when pc >= ROM0SIZE (external ROM).
"""


def reg1(x):               # exec.pas Reg1
    return ((x >> 1) & 0x38) | (x & 0x07)


def rl1(x, y):             # exec.pas Rl1
    return ((x >> 1) & 0x38) | (y >> 5)


def im6(x, y):             # exec.pas Im6
    return (y & 0x1F) | ((~x << 2) & 0x20)


def regbank(op0):          # decode.pas: regbank := (not op0 shl 3) and $40
    return ((~op0 & 0xFF) << 3) & 0x40


def _byte1_for_reg(op0, target):
    """Find a byte1 whose decoded register index == target (bank included)."""
    bank = regbank(op0)
    for b1 in range(256):
        if (bank | reg1(b1)) == target:
            return b1
    raise ValueError(f"no byte1 maps to reg ${target:02X} for opcode ${op0:02X}")


def _xy_for_array(op0, first, last, ctrl, force_high=True):
    """Find (byte1,byte2) giving array [first..last] low-regs and control ctrl.

    force_high sets bit7 of byte1 (selects the high table half, e.g. STLEM vs
    GST); clear it for first-half opcodes like LDM. bit7 doesn't affect the
    Reg1/Rl1/Im6 decode, so it can be set freely.
    """
    bank = regbank(op0)
    for x in range(256):
        if (bank | reg1(x)) != first:
            continue
        for y in range(256):
            if (bank | rl1(x, y)) == last and im6(x, y) == (ctrl & 0x3F):
                return (x | 0x80) if force_high else (x & 0x7F), y
    raise ValueError(f"no x,y for array ${first:02X}..${last:02X} ctrl ${ctrl:02X}")


def _xy_for_regrange(op0, first, last):
    """(byte1,byte2) for a register range [first..last], bit7 clear (first half)."""
    bank = regbank(op0)
    for x in range(128):
        if (bank | reg1(x)) != first:
            continue
        for y in range(256):
            if (bank | rl1(x, y)) == last:
                return x & 0x7F, y
    raise ValueError(f"no x,y for regrange ${first:02X}..${last:02X}")


CC = {"": 0, "LZ": 2, "UZ": 3, "NZ": 4, "V": 5, "H": 6, "C": 7}


class Asm:
    def __init__(self, org):
        self.org = org          # CPU address where this code is placed
        self.buf = bytearray()
        self.labels = {}
        self.fixups = []        # (pos, label) for 16-bit absolute targets

    def _here(self):
        return self.org + len(self.buf)

    def label(self, name):
        self.labels[name] = self._here()

    # --- control flow ---
    def _target(self, dst):
        if isinstance(dst, str):
            self.fixups.append((len(self.buf), dst))
            return 0, 0
        return (dst >> 8) & 0xFF, dst & 0xFF

    def jmp(self, dst, cc=""):
        op0 = 0x70 | CC[cc]
        hi, lo = self._target(dst)
        self.buf += bytes([op0, hi, lo])

    def cal(self, dst, cc=""):
        op0 = 0x60 | CC[cc]
        hi, lo = self._target(dst)
        self.buf += bytes([op0, hi, lo])

    def rtn(self):
        self.buf += bytes([0x58])

    def ldw(self, idx, imm16):          # LDW I<idx>, imm16  ($40|idx, hi, lo)
        self.buf += bytes([0x40 | (idx & 7), (imm16 >> 8) & 0xFF, imm16 & 0xFF])

    # --- register immediate (byte1 bit7 set => bit8=1 table half) ---
    def _reg_imm(self, op0, reg, imm):
        b1 = _byte1_for_reg(op0, reg) | 0x80   # ensure bit8 set
        self.buf += bytes([op0, b1, imm & 0xFF])

    def ld(self, reg, imm):             # LD reg, imm8   (idx $156)
        self._reg_imm(0x56, reg, imm)

    def sb(self, reg, imm):             # SB reg, imm8   (idx $103) sets flags
        self._reg_imm(0x03, reg, imm)

    def ad(self, reg, imm):             # AD reg, imm8   (idx $10A)
        self._reg_imm(0x0A, reg, imm)

    # --- LCD block transfers ---
    def stlom(self, first, last, ctrl):  # STLOM: 1 nibble (low) per reg, OP from ctrl
        op0 = 0xD7
        x, y = _xy_for_array(op0, first, last, ctrl)
        self.buf += bytes([op0, x, y])

    def stlem(self, first, last, ctrl):  # STLEM: 2 nibbles per reg
        op0 = 0xD6
        x, y = _xy_for_array(op0, first, last, ctrl)
        self.buf += bytes([op0, x, y])

    def ldm(self, first, last, ireg=0):  # LDM regs[first..last] <- (I<ireg>)+
        op0 = 0xB0 | (ireg & 3)          # PostIncw, first table half
        x, y = _xy_for_regrange(op0, first, last)
        self.buf += bytes([op0, x, y])

    def pst(self, port, imm):            # PST KO/IF/AS/IE, imm8  (PstIm8, 2 bytes)
        op0 = {"KO": 0xC0, "IF": 0xC1, "AS": 0xC2, "IE": 0xC3}[port]
        self.buf += bytes([op0, imm & 0xFF])

    def raw(self, *bytes_):
        self.buf += bytes(bytes_)

    def assemble(self):
        for pos, name in self.fixups:
            tgt = self.labels[name]
            self.buf[pos + 1] = (tgt >> 8) & 0xFF
            self.buf[pos + 2] = tgt & 0xFF
        return bytes(self.buf)


# control-bit constants (def.pas)
OP_bit = 0x20
LCDCE = 0x01
CMD = OP_bit | LCDCE   # 0x21  command nibble
DAT = LCDCE            # 0x01  data nibble


if __name__ == "__main__":
    # self-test: encode a couple of instructions and print bytes
    a = Asm(0x38F7)
    a.ld(0x40, 0x02)
    a.ldw(0, 0x1234)
    a.jmp(0xB13E)
    a.stlom(0x40, 0x44, CMD)
    a.stlem(0x48, 0x4F, DAT)
    print(" ".join(f"{b:02X}" for b in a.assemble()))
