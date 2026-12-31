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


def reg2(x):               # exec.pas Reg2 (direct-register form only)
    if x & 0x10:
        return None        # indirect (via asreg) -- not used by the assembler
    return (((x >> 5) | ((x << 3) & 0x38)) | 0x40)


def _byte1_reg1(src, hi7):
    """byte1 whose Reg1 == src (0..3F), with bit7 set per the table half."""
    for b in range(256):
        if reg1(b) == src and ((b >> 7) & 1) == (1 if hi7 else 0):
            return b
    raise ValueError(f"no byte1 Reg1==${src:02X}")


def _byte2_reg2(dst):
    """byte2 (direct form, bit4 clear) whose Reg2 == dst (bank-1 $40..$7F)."""
    for x in range(256):
        if (x & 0x10) == 0 and reg2(x) == dst:
            return x
    raise ValueError(f"no byte2 Reg2==${dst:02X}")


def reg3(x1, x2):          # exec.pas Reg3 (direct array form)
    if x2 & 0x10:
        return None
    return (((x1 & 7) | ((x2 << 3) & 0x38)) | 0x40)


def _xy_for_aluarr(dstf, srcf, n):
    """(byte1,byte2) for an n-register array ALU op: dst[dstf..] op= src[srcf..].

    src array in bank 0 (Reg1/Rl1), dst array in bank 1 (Reg3), direct form
    (AsLimit = none, so dst length follows src). bit7 of byte1 clear -> first
    table half (ADM/SBM at $12/$13).
    """
    for x1 in range(128):                      # bit7 clear
        if reg1(x1) != srcf:
            continue
        for x2 in range(256):
            if x2 & 0x10:
                continue
            if rl1(x1, x2) == srcf + (n - 1) and reg3(x1, x2) == dstf:
                return x1, x2
    raise ValueError(f"no x,y for array dst${dstf:02X} src${srcf:02X} n{n}")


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
        self.rawspans = []      # (pos, length): data written with raw() (not instructions; for tools/nmopt.py)

    def _here(self):
        return self.org + len(self.buf)

    def label(self, name):
        assert name not in self.labels or self.labels[name] == self._here(), f"label {name} defined twice"
        self.labels[name] = self._here()

    # --- control flow ---
    def _target(self, dst):
        if isinstance(dst, str):
            self.fixups.append((len(self.buf), dst))
            return 0, 0
        return (dst >> 8) & 0xFF, dst & 0xFF

    def jmp(self, dst, cc="", neg=False):
        # cc="" -> unconditional ($70). cc + neg=False -> Cond (jump if flag&cc).
        # cc + neg=True -> NotCond (jump if not flag&cc).
        op0 = (0x78 if neg else 0x70) | CC[cc]
        hi, lo = self._target(dst)
        self.buf += bytes([op0, hi, lo])

    def cal(self, dst, cc=""):
        op0 = 0x60 | CC[cc]
        hi, lo = self._target(dst)
        self.buf += bytes([op0, hi, lo])

    def rtn(self):
        self.buf += bytes([0x58])

    def ldw(self, idx, imm16):          # LDW I<idx>, imm16  ($40|idx, hi, lo); imm16 may be a label
        hi, lo = self._target(imm16)
        self.buf += bytes([0x40 | (idx & 7), hi, lo])

    # --- register immediate (byte1 bit7 set => bit8=1 table half) ---
    def _reg_imm(self, op0, reg, imm):
        b1 = _byte1_for_reg(op0, reg) | 0x80   # ensure bit8 set
        self.buf += bytes([op0, b1, imm & 0xFF])

    def ld(self, reg, imm):             # LD reg, imm8 -> bank 1   (idx $156)
        self._reg_imm(0x56, reg, imm)

    def ld0(self, reg, imm):            # LD reg, imm8 -> bank 0   (idx $15E)
        self._reg_imm(0x5E, reg, imm)

    def sb(self, reg, imm):             # SB reg, imm8   (idx $103) sets flags
        self._reg_imm(0x03, reg, imm)

    def ad(self, reg, imm):             # AD reg, imm8   (idx $10A)
        self._reg_imm(0x0A, reg, imm)

    def an(self, reg, imm):             # AND reg, imm8 -> bank 1 (idx $104); sets NZ
        self._reg_imm(0x04, reg, imm)

    def an0(self, reg, imm):            # AND reg, imm8 -> bank 0 (idx $10C); sets NZ
        self._reg_imm(0x0C, reg, imm)

    def st_inc(self, reg, ireg):        # (I<ireg>) += 1 ; [I] <- reg(bank1)  (StMemoReg $80..$82)
        op0 = 0x80 | (ireg & 3)
        b1 = _byte1_for_reg(op0, reg) & 0x7F
        self.buf += bytes([op0, b1])

    def ld_dec(self, reg, ireg):        # reg(bank1) <- [I] ; (I<ireg>) -= 1  (LdRegMemo $A4..$A7)
        op0 = 0xA4 | (ireg & 3)
        b1 = _byte1_for_reg(op0, reg) & 0x7F
        self.buf += bytes([op0, b1])

    def ijmp(self, lo, hi):             # pc <- hi(bank1):lo(bank0)  (NotCond IJMP $50)
        b1 = _byte1_reg1(lo & 0x3F, hi7=False)
        self.buf += bytes([0x50, b1, _byte2_reg2(hi)])

    def xr(self, reg, imm):             # XOR reg, imm8 -> bank 1 (idx $107)
        self._reg_imm(0x07, reg, imm)

    def xorrr(self, dst, src):          # dst(bank1) ^= src(bank0)  (Xreg OpXr $07)
        self._xreg(0x07, dst, src, hi7=False)

    def rod(self, reg):                 # rotate reg right through carry (RotReg OpRod, $F6)
        b1 = _byte1_for_reg(0xF6, reg)
        self.buf += bytes([0xF6, b1])

    def stc(self, scratch=0x5F):        # set carry: INV always sets C (4 cycles); scratch is inverted
        self.inv(scratch)

    def inv(self, reg):                 # one's complement reg (UnReg OpInv, $F0)
        b1 = _byte1_for_reg(0xF0, reg)
        self.buf += bytes([0xF0, b1])

    def rou(self, reg):                 # rotate reg left through carry (RotReg OpRou, $E6)
        b1 = _byte1_for_reg(0xE6, reg)
        self.buf += bytes([0xE6, b1])

    def clc(self, scratch=0x5F):        # clear carry: AND always clears C (10 cycles); scratch unchanged
        self.an(scratch, 0xFF)

    def gst_ki(self, reg):              # GST reg <- ki  (key input port, idx $151)
        b1 = _byte1_reg1(reg & 0x3F, hi7=True)
        self.buf += bytes([0x51, b1])

    # --- LCD block transfers ---
    def stlom(self, first, last, ctrl):  # STLOM: 1 nibble (low) per reg, OP from ctrl
        op0 = 0xD7
        x, y = _xy_for_array(op0, first, last, ctrl)
        self.buf += bytes([op0, x, y])

    def stlem(self, first, last, ctrl):  # STLEM: 2 nibbles per reg
        op0 = 0xD6
        x, y = _xy_for_array(op0, first, last, ctrl)
        self.buf += bytes([op0, x, y])

    def ldm(self, first, last, ireg=0, bank1=True):  # LDM regs <- (I<ireg>)+
        op0 = (0xB0 if bank1 else 0xB8) | (ireg & 3)  # PostIncw; B0->bank1, B8->bank0
        x, y = _xy_for_regrange(op0, first, last)
        self.buf += bytes([op0, x, y])

    def ldmd(self, first, last, ireg=0, bank1=True):  # LDM regs <- (I<ireg>)-: walks first, first-1, .. last (wrapping), so reg j still maps to base + j
        op0 = (0xB4 if bank1 else 0xBC) | (ireg & 3)  # PostDecw
        x, y = _xy_for_regrange(op0, first, last)
        self.buf += bytes([op0, x, y])

    def stm(self, first, last, ireg=2, bank1=True):  # STM (I<ireg>) <- regs, pre-increment, 8 + 4n cycles
        op0 = (0x90 if bank1 else 0x98) | (ireg & 3)
        x, y = _xy_for_regrange(op0, first, last)
        self.buf += bytes([op0, x, y])

    def stmd(self, first, last, ireg=2, bank1=True):  # STM (-I) <- regs: pre-decrement, walking first, first-1, .. last (wrapping in the group of 8)
        op0 = (0x94 if bank1 else 0x9C) | (ireg & 3)
        x, y = _xy_for_regrange(op0, first, last)
        self.buf += bytes([op0, x, y])

    def pst(self, port, imm):            # PST KO/IF/AS/IE, imm8  (PstIm8, 2 bytes)
        op0 = {"KO": 0xC0, "IF": 0xC1, "AS": 0xC2, "IE": 0xC3}[port]
        self.buf += bytes([op0, imm & 0xFF])

    # --- register-to-register (Xreg: dst in bank 1, src in bank 0) ---
    def _xreg(self, op0, dst, src, hi7):
        b1 = _byte1_reg1(src & 0x3F, hi7)
        b2 = _byte2_reg2(dst)
        self.buf += bytes([op0, b1, b2])

    def movrr(self, dst, src):           # dst(bank1) <- src(bank0)  (Xreg OpLd $154)
        self._xreg(0x54, dst, src, hi7=True)

    def movrr0(self, dst, src):          # dst(bank0) <- src(bank1)  (Yreg OpLd $15C)
        b1 = _byte1_reg1(dst & 0x3F, hi7=True)
        b2 = _byte2_reg2(src)
        self.buf += bytes([0x5C, b1, b2])

    def addrr(self, dst, src):           # dst <- dst + src  (Xreg OpAd, $02)
        self._xreg(0x02, dst, src, hi7=False)

    def subrr(self, dst, src):           # dst <- dst - src  (Xreg OpSb, $03)
        self._xreg(0x03, dst, src, hi7=False)

    def pstfl(self, src):                # flag register <- src  (PstReg OpFl, $C5, first half)
        b1 = _byte1_for_reg(0xC5, src) & 0x7F   # bit7 clear -> $C5 (not $1C5 = LDLO)
        self.buf += bytes([0xC5, b1])

    # --- multi-byte (array) ALU: dst[bank1] op= src[bank0], carry chained ---
    def addm(self, dstf, srcf, n=2):     # ADM: n-byte add (Xary OpAd, $12)
        x1, x2 = _xy_for_aluarr(dstf, srcf, n)
        self.buf += bytes([0x12, x1, x2])

    def subm(self, dstf, srcf, n=2):     # SBM: n-byte subtract (Xary OpSb, $13)
        x1, x2 = _xy_for_aluarr(dstf, srcf, n)
        self.buf += bytes([0x13, x1, x2])

    def andm(self, dstf, srcf, n=8):     # ANM: n-byte AND (Xary OpAn, $14), 6 + 4n cycles
        x1, x2 = _xy_for_aluarr(dstf, srcf, n)
        self.buf += bytes([0x14, x1, x2])

    def orm(self, dstf, srcf, n=8):      # ORM: n-byte OR (Xary OpOr, $16), 6 + 4n cycles
        x1, x2 = _xy_for_aluarr(dstf, srcf, n)
        self.buf += bytes([0x16, x1, x2])

    def xrm(self, dstf, srcf, n=8):      # XRM: n-byte XOR (Xary OpXr, $17), bank-1 run dst ^= bank-0 run src
        x1, x2 = _xy_for_aluarr(dstf, srcf, n)
        self.buf += bytes([0x17, x1, x2])

    def nam(self, dstf, srcf, n=8):      # NAM: n-byte NAND (Xary OpNa, $15), dst = ~(dst & src); sets C, V, H
        x1, x2 = _xy_for_aluarr(dstf, srcf, n)
        self.buf += bytes([0x15, x1, x2])

    def xrm0(self, dstf, srcf, n=8):     # XRM, banks swapped: bank-0 run dst ^= bank-1 run src (Yary $1F)
        x1, x2 = _xy_for_aluarr(srcf, dstf, n)
        self.buf += bytes([0x1F, x1, x2])

    def nam0(self, dstf, srcf, n=8):     # NAM, banks swapped: bank-0 run dst = ~(dst & bank-1 run src) (Yary $1D)
        x1, x2 = _xy_for_aluarr(srcf, dstf, n)
        self.buf += bytes([0x1D, x1, x2])

    # --- unary / rotate ops on a register run (UnAry / RotAry). The run stays inside one aligned group
    #     of 8 registers (exec.pas NextReg wraps the low 3 bits). Upward ops walk first -> last with
    #     first < last; downward ops (byd, did, rod) walk from the higher register down. ---
    def _unary_run(self, op1, first, last, down):
        assert (first & ~7) == (last & ~7), "run must stay in one aligned group of 8"
        assert (first > last) == down or first == last, "upward ops need first <= last, downward first >= last"
        bank1 = first >= 0x40
        op = op1 if bank1 else op1 | 0x08          # bit 3 clear selects bank 1 (regbank)
        if bank1:
            x, y = first & 7, ((first >> 3) & 7) | ((last & 7) << 5)
            assert reg3(x, y) == first
        else:
            x, y = ((first & 0x38) << 1) | (first & 7), (last & 7) << 5
            assert reg1(x) == first and regbank(op) == 0
        self.buf += bytes([op, x, y])

    def byum(self, first, last):         # BYUM: shift the run up a byte: r[first+1..last] = old r[first..last-1], r[first] = 0
        self._unary_run(0xE3, first, last, False)

    def bydm(self, first, last):         # BYDM: shift down a byte, walking first (high) -> last (low): r[first-1] = old r[first]..., r[first] = 0
        self._unary_run(0xF3, first, last, True)

    def dium(self, first, last):         # DIUM: shift the run up a nibble (first is the least significant byte), 0 in
        self._unary_run(0xE5, first, last, False)

    def didm(self, first, last):         # DIDM: shift the run down a nibble (first is the most significant byte), 0 in
        self._unary_run(0xF5, first, last, True)

    def roum(self, first, last):         # ROUM: rotate the run left a bit through carry (first least significant)
        self._unary_run(0xE7, first, last, False)

    def rodm(self, first, last):         # RODM: rotate the run right a bit through carry (first most significant)
        self._unary_run(0xF7, first, last, True)

    def andm0(self, dstf, srcf, n=8):    # ANM: n-byte AND, dst in bank 0, src in bank 1 (Yary $1C)
        x1, x2 = _xy_for_aluarr(srcf, dstf, n)
        self.buf += bytes([0x1C, x1, x2])

    def orm0(self, dstf, srcf, n=8):     # ORM: n-byte OR, dst in bank 0, src in bank 1 (Yary $1E)
        x1, x2 = _xy_for_aluarr(srcf, dstf, n)
        self.buf += bytes([0x1E, x1, x2])

    def addm0(self, dstf, srcf, n=2):    # ADM: n-byte add, dst in bank 0, src in bank 1 (Yary $1A)
        x1, x2 = _xy_for_aluarr(srcf, dstf, n)
        self.buf += bytes([0x1A, x1, x2])

    def subm0(self, dstf, srcf, n=2):    # SBM: n-byte subtract, dst in bank 0, src in bank 1 (Yary $1B)
        x1, x2 = _xy_for_aluarr(srcf, dstf, n)
        self.buf += bytes([0x1B, x1, x2])

    def tsbm(self, dstf, srcf, n=2):     # TSBM: flags of bank-1 run dst - bank-0 run src, not stored
        x1, x2 = _xy_for_aluarr(dstf, srcf, n)  # (TXary $33: carry = dst < src, unsigned)
        self.buf += bytes([0x33, x1, x2])

    def tsbm0(self, dstf, srcf, n=2):    # TSBM: flags of bank-0 run dst - bank-1 run src, not stored
        x1, x2 = _xy_for_aluarr(srcf, dstf, n)  # (TYary $3B: carry = dst < src, unsigned)
        self.buf += bytes([0x3B, x1, x2])

    # --- indexed loads: address = I<ireg> + an offset register (bank 0); I is not changed ---
    def ld_ro(self, dst, off, ireg=0):   # dst(bank1) <- (I + off(bank0))  (LdRegRegOffs $1A0), 18 cycles
        self.buf += bytes([0xA0 | (ireg & 3), _byte1_reg1(off, True), _byte2_reg2(dst)])

    def ldm_ro(self, dstf, off, n, ireg=0):
        """dst[n](bank1) <- n bytes at (I + off(bank0)) (LdmAryRegOffs $1B0), 14 + 4n cycles.
        The bank-0 run off..off+n-1 only sets the count; only off is read."""
        for x1 in range(128):
            if reg1(x1) != off: continue
            for x2 in range(256):
                if not x2 & 0x10 and rl1(x1, x2) == off + n - 1 and reg3(x1, x2) == dstf:
                    self.buf += bytes([0xB0 | (ireg & 3), x1 | 0x80, x2]); return
        raise ValueError(f"no x,y for ldm_ro dst${dstf:02X} off${off:02X} n{n}")

    def raw(self, *bytes_):
        if bytes_: self.rawspans.append((len(self.buf), len(bytes_)))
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


def _andrr(self, dst, src): self._xreg(0x04, dst, src, hi7=False)   # dst(b1) &= src(b0)
def _orrr(self, dst, src): self._xreg(0x06, dst, src, hi7=False)    # dst(b1) |= src(b0)
Asm.andrr = _andrr
Asm.orrr = _orrr


# ---------------------------------------------------------------------------------------------------
# Previously unused opcodes (decoders: src/decode.pas dtab, handlers: src/exec.pas). Each is checked
# on the emulator by tools/optest.py. Index registers: I0 = IX, I1 = IY, I2 = IZ, I3 = SP.

def _adw(self, ireg, imm):               # ADW I, imm8: I += imm (AdwSbw $48), 2 bytes
    self.buf += bytes([0x48 | (ireg & 3), imm & 0xFF])
def _sbw(self, ireg, imm):               # SBW I, imm8: I -= imm (AdwSbw $4C)
    self.buf += bytes([0x4C | (ireg & 3), imm & 0xFF])
def _st_imm(self, ireg, imm, mode="inc"):  # ST (I), imm8: mode inc = (+I), "w" = (I), dec = (-I) (StMemoIm8)
    self.buf += bytes([{"inc": 0xC8, "w": 0xD0, "dec": 0xD8}[mode] | (ireg & 3), imm & 0xFF])
def _ld_io(self, dst, ireg, off, minus=False):   # dst(bank0) <- (I +/- imm8); I unchanged (LdRegImOffs $1A8/$1AC)
    self.buf += bytes([(0xAC if minus else 0xA8) | (ireg & 3), _byte1_reg1(dst, True), off & 0xFF])
def _st_io(self, src, ireg, off, minus=False):   # (I +/- imm8) <- src(bank0) (StImOffsReg $188/$18C)
    self.buf += bytes([(0x8C if minus else 0x88) | (ireg & 3), _byte1_reg1(src, True), off & 0xFF])
def _run_io(self, op0, first, last, off):
    x, y = _xy_for_array(op0, first, last, off, force_high=True)
    assert reg1(x) == first and rl1(x, y) == last and im6(x, y) == off
    self.buf += bytes([op0, x, y])
def _ldm_io(self, first, last, ireg, off, minus=False):  # bank0 run <- (I +/- imm6)..; minus walks regs down
    _run_io(self, (0xBC if minus else 0xB8) | (ireg & 3), first, last, off)
def _stm_io(self, first, last, ireg, off, minus=False):  # (I +/- imm6).. <- bank0 run (StmImOffsAry $198/$19C)
    _run_io(self, (0x9C if minus else 0x98) | (ireg & 3), first, last, off)
def _aryim(op1):                          # AryIm6 / TAryIm6: run op= imm6 (imm only into the first reg,
    def f(self, first, last, imm):        # carry chained); bank from first; LDM fill puts imm in every reg
        assert 0 <= imm < 64, f"6-bit immediate: {imm}"
        op0 = op1 | (0 if first >= 0x40 else 0x08)
        x, y = _xy_for_array(op0, first, last, imm, force_high=True)
        self.buf += bytes([op0, x, y])
    return f
def _exch(op0):                           # ExchReg: dst(bank1), src(bank0)
    def f(self, dst, src):
        self.buf += bytes([op0, _byte1_reg1(src, True), _byte2_reg2(dst)])
    return f
def _exchm(op0):                          # ExchAry: bank1 run dst <-> bank0 run src, n regs
    def f(self, dstf, srcf, n):
        x1, x2 = _xy_for_aluarr(dstf, srcf, n)
        self.buf += bytes([op0, x1 | 0x80, x2])
    return f
def _bup(self): self.buf += bytes([0xE2])  # BUP: (+IZ) <- (+IX), repeated until IX == IY; 14 cycles/byte
def _bdn(self): self.buf += bytes([0xF2])  # BDN: (-IZ) <- (-IX), same
def _search(op1):                         # SUP/SDN reg, I: (+/-I) until = reg or I == IY; 16 cycles/byte
    def f(self, reg, ireg=0):
        op0 = op1 | (ireg & 3)                # SUP compares with a bank-1 reg, SDN with a bank-0 reg
        assert (reg >= 0x40) == (regbank(op0) != 0), "SUP needs a bank-1 reg, SDN a bank-0 reg"
        self.buf += bytes([op0, _byte1_reg1(reg & 0x3F, True)])
    return f
def _unreg(op1, hi7):                     # UnReg one register; bank from the register
    def f(self, reg):
        op0 = op1 | (0 if reg >= 0x40 else 0x08)
        b1 = _byte1_for_reg(op0, reg)
        self.buf += bytes([op0, (b1 | 0x80) if hi7 else (b1 & 0x7F)])
    return f
def _bit_i(self, reg, imm):               # BIT reg, imm8: flags of (~reg & imm), nothing stored ($152/$15A)
    self._reg_imm(0x52 if reg >= 0x40 else 0x5A, reg, imm)

Asm.adw, Asm.sbw, Asm.st_imm = _adw, _sbw, _st_imm
Asm.ld_io, Asm.st_io, Asm.ldm_io, Asm.stm_io = _ld_io, _st_io, _ldm_io, _stm_io
Asm.adbm_i, Asm.sbbm_i, Asm.adm_i, Asm.sbm_i = _aryim(0x10), _aryim(0x11), _aryim(0x12), _aryim(0x13)
Asm.ldm_fill = _aryim(0x57)
Asm.tadm_i, Asm.tsbm_i = _aryim(0x32), _aryim(0x33)
Asm.swp2, Asm.xcls, Asm.xc, Asm.xchs = _exch(0x14), _exch(0x16), _exch(0x1C), _exch(0x1E)
Asm.swpm, Asm.xclsm, Asm.xcm, Asm.xchsm = _exchm(0x15), _exchm(0x17), _exchm(0x1D), _exchm(0x1F)
Asm.bup, Asm.bdn = _bup, _bdn
Asm.sup, Asm.sdn = _search(0x34), _search(0x3C)
Asm.cmp, Asm.swp = _unreg(0xE0, False), _unreg(0xE0, True)   # CMP = negate; SWP = swap nibbles
# The other 4-cycle single-register ops (2 bytes, no extra cycles; measured in the emulator)
Asm.biu = _unreg(0xE4, True)     # BIU: shift left 1, 0 in; carry = old bit 7
Asm.diu = _unreg(0xE5, True)     # DIU: shift left 4; carry cleared
Asm.did = _unreg(0xF5, True)     # DID: shift right 4; carry cleared
Asm.byu = _unreg(0xE3, True)     # BYU: byte shift up: register <- 0; carry cleared
Asm.byd = _unreg(0xF3, True)     # BYD: byte shift down: register <- 0; carry cleared
Asm.cmpb = _unreg(0xE4, False)   # CMPB: BCD negate (0 - x, decimal); carry set unless x = 0
Asm.mtb = _unreg(0xE6, True)     # MTB: BCD double (x + x, decimal); carry from the add
Asm.cmpm = lambda self, first, last: self._unary_run(0xE1, first, last, False)   # multi-byte negate
Asm.invm = lambda self, first, last: self._unary_run(0xF1, first, last, False)
Asm.bit_i = _bit_i


# --- shifts without clear-carry (clc costs 10 cycles): rotate through the stale carry, then mask once.
#     4 bits is a nibble swap (swp 4 / dium, didm 14 for 2 bytes). Flags are NOT those of a plain shift:
#     the closing AND clears C. Bank-1 registers only (an).
def _rotplan(n, left, width=8):
    """Shortest SWP/ROU/ROD sequence that leaves x << n (or >> n) under one mask, whatever the stale carry.
    Found by trying every sequence up to 4 ops on all 256 values and both carries (all ops cost 4)."""
    import itertools
    fm = ((1 << width) - 1) if left else (0xFF << (8 - width)) & 0xFF   # the field that matters: low (<<) or high (>>) bits
    want = (lambda x: ((x & fm) << n) & 255) if left else (lambda x: (x & fm) >> n)
    mask = (fm << n) & 0xFF if left else fm >> n
    def step(op, x, c):
        if op == "swp": return ((x << 4) | (x >> 4)) & 255, c
        if op == "rou": return ((x << 1) | c) & 255, x >> 7
        return (x >> 1) | (c << 7), x & 1
    for L in range(1, 5):
        for seq in itertools.product(("swp", "rou", "rod"), repeat=L):
            ok = True
            for x in range(256):
                for c in (0, 1):
                    y, cc = x, c
                    for op in seq: y, cc = step(op, y, cc)
                    if y & mask != want(x): ok = False; break
                if not ok: break
            if ok: return seq, mask
    raise ValueError(n)
_ROT = {}
def _shift(self, r, n, left, width=8):            # width: only the low (<<) / high (>>) width bits are shifted in
    assert 1 <= n <= 7 and r >= 0x40
    if (n, left, width) not in _ROT: _ROT[(n, left, width)] = _rotplan(n, left, width)
    seq, mask = _ROT[(n, left, width)]
    for op in seq: getattr(self, op)(r)
    self.an(r, mask)
def _shl(self, r, n, width=8): _shift(self, r, n, True, width)     # r <<= n (one byte)
def _shr(self, r, n, width=8): _shift(self, r, n, False, width)    # r >>= n (one byte, unsigned)
def _shl16(self, lo, hi, n):             # hi:lo <<= n (n = 1..4)
    assert 1 <= n <= 4 and lo >= 0x40 and hi == lo + 1
    if n == 4: self.dium(lo, hi); return
    for _ in range(n): self.rou(lo); self.rou(hi)
    self.an(lo, (0xFF << n) & 0xFF)
def _shr16(self, lo, hi, n):             # hi:lo >>= n (unsigned, n = 1..4)
    assert 1 <= n <= 4 and lo >= 0x40 and hi == lo + 1
    if n == 4: self.didm(hi, lo); return
    for _ in range(n): self.rod(hi); self.rod(lo)
    self.an(hi, 0xFF >> n)
Asm.shl, Asm.shr, Asm.shl16, Asm.shr16 = _shl, _shr, _shl16, _shr16
