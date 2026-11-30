#!/usr/bin/env python3
"""NM-320 (NEC uPD1007 / Casio fx-7000G) opcode tables, disassembler and a
small assembler.

Internal-ROM model (confirmed from the emulator, src/def.pas FetchOpcode):
  * The internal program ROM (rom0.bin) is a linear array of fixed 3-byte
    WORDS. One instruction = one word. pc counts words.
  * The 9-bit opcode index = byte0 | (bit7(byte1) << 8).
  * Operand data lives in byte1 (low 7 bits) and byte2 of the same word.

The 512-entry decode table is parsed directly out of src/decode.pas so this
file stays in lock-step with the emulator it targets.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DECODE_PAS = os.path.join(HERE, os.pardir, "src", "decode.pas")


def load_table(path=DECODE_PAS):
    """Return list of 512 dicts: {'fetch','op','mnem'} indexed by 9-bit opcode.

    decode.pas lists the table in two blocks of 256 (bit8=0 then bit8=1), each
    annotated '{ code $XX, MNEM }'. We read them in file order.
    """
    text = open(path).read()
    # grab the dtab array body
    body = text[text.index("dtab:"):]
    row = re.compile(
        r"\(\s*@(\w+)\s*,\s*(@\w+|nil)\s*\)\s*,?\s*\{\s*code\s*\$([0-9A-Fa-f]+)\s*,\s*(.*?)\s*\}"
    )
    rows = []
    for m in row.finditer(body):
        fetch, op, code, mnem = m.groups()
        rows.append({"fetch": fetch, "op": (op[1:] if op.startswith("@") else None),
                     "code": int(code, 16), "mnem": mnem})
        if len(rows) == 512:
            break
    assert len(rows) == 512, f"parsed {len(rows)} rows, expected 512"
    return rows


# How many operand bytes (byte1, byte2) each operand-fetch proc meaningfully
# uses, for pretty-printing.  The word is always 3 bytes regardless.
TWO_BYTE = {
    "Xreg", "Yreg", "TXreg", "TYreg", "ExchReg", "Xary", "Yary", "TXary",
    "TYary", "RegIm8", "TRegIm8", "AryIm6", "TAryIm6", "Ldw", "Cond",
    "NotCond", "KeyCond", "NotKeyCond", "StMemoReg", "StmMemoAry",
    "LdRegMemo", "LdmAryMemo", "StMemoIm8", "StRegOffsReg", "StImOffsReg",
    "StmRegOffsAry", "StmImOffsAry", "LdRegRegOffs", "LdRegImOffs",
    "LdmAryRegOffs", "LdmAryImOffs", "UnAry", "RotAry", "Mtbm", "UnReg",
    "RotReg", "BlockCopy", "BlockSearch",
    # LCD transfer ops: reg/array byte + control byte -> 2 operand bytes
    "Ldle", "Ldlo", "Stle", "Stlo", "Ldlem", "Ldlom", "Stlem", "Stlom",
}
ONE_BYTE = {"AdwSbw", "PstIm8", "PstReg", "Gst", "Cani", "Trap"}
ZERO_BYTE = {"Rtn", "Rti", "Nop", "Off"}

COND = ["", "", "LZ", "UZ", "NZ", "V", "H", "C"]  # cc[] in exec.pas


def disasm_word(w0, w1, w2):
    """Decode a single 3-byte internal-ROM word -> (index, text)."""
    idx = w0 | ((w1 >> 7) << 8)
    e = TABLE[idx]
    f, mnem = e["fetch"], e["mnem"]
    cc = COND[w0 & 7]
    # nicely format the instructions the assembler/hijack cares about
    if f == "Ldw":
        reg = w0 & 7
        return idx, f"LDW  I{reg}, ${w1:02X}{w2:02X}"
    if e["op"] == "Jump":
        tgt = (w1 << 8) | w2
        return idx, f"JMP{('.'+cc) if cc else '  '} ${tgt:04X}"
    if e["op"] == "Call":
        tgt = (w1 << 8) | w2
        return idx, f"CAL{('.'+cc) if cc else '  '} ${tgt:04X}"
    if e["op"] == "Ijmp":
        return idx, f"IJMP{('.'+cc) if cc else ' '} (r{w1:02X},r{w2:02X})"
    if f == "Rtn":
        return idx, "RTN"
    if f == "Rti":
        return idx, "RTI"
    if f == "Off":
        return idx, "OFF"
    if f == "Nop":
        return idx, "NOP"
    if f == "PstIm8":
        port = {"OpKo": "KO", "OpIf": "IF", "OpAs": "AS", "OpIe": "IE"}.get(e["op"], e["op"])
        return idx, f"PST  {port}, ${w2:02X}"
    if f == "PstReg":
        port = {"OpKo": "KO", "OpFl": "FL", "OpAs": "AS", "OpIe": "IE"}.get(e["op"], e["op"])
        return idx, f"PST  {port}, r{w1:02X}"
    if f == "Gst":
        return idx, f"GST  r{w1:02X}, {e['op']}"
    nb = 2 if f in TWO_BYTE else (1 if f in ONE_BYTE else 0)
    if nb == 2:
        return idx, f"{mnem:<6} ${w1:02X},${w2:02X}"
    if nb == 1:
        return idx, f"{mnem:<6} ${w2:02X}"
    return idx, mnem


def nbytes_of(entry):
    """Number of operand bytes an instruction consumes (byte-serial mode)."""
    f = entry["fetch"]
    if f in TWO_BYTE:
        return 2
    if f in ONE_BYTE:
        return 1
    return 0


def disasm_serial(rom1, start, count):
    """Byte-serial decode (external ROM / rom1): variable-length instructions.

    idx = byte0 | (bit7(byte1) << 8); instruction length = 1 + operand bytes.
    """
    out = []
    pc = start
    for _ in range(count):
        if pc + 2 >= len(rom1):
            break
        w0, w1, w2 = rom1[pc], rom1[pc + 1], rom1[pc + 2]
        idx, txt = disasm_word(w0, w1, w2)
        length = 1 + nbytes_of(TABLE[idx])
        out.append((pc, rom1[pc:pc + length], idx, txt))
        pc += length
    return out


def disasm(rom0, start=0, count=None):
    n = len(rom0) // 3
    if count is None:
        count = n - start
    out = []
    for i in range(start, min(start + count, n)):
        w0, w1, w2 = rom0[3 * i], rom0[3 * i + 1], rom0[3 * i + 2]
        idx, txt = disasm_word(w0, w1, w2)
        out.append((i, w0, w1, w2, idx, txt))
    return out


TABLE = load_table()


if __name__ == "__main__":
    rom0 = bytearray(open(os.path.join(HERE, os.pardir, "rom", "rom0.bin"), "rb").read())
    args = sys.argv[1:]
    start = int(args[0], 0) if args else 0
    count = int(args[1], 0) if len(args) > 1 else 48
    for i, w0, w1, w2, idx, txt in disasm(rom0, start, count):
        print(f"{i:04X}: {w0:02X} {w1:02X} {w2:02X}   {txt}")
