"""Frame code as a script, for the disk: the C64 rebuilds the 6502 (c64gen.s) as the loader fills the REU.

A frame's interrupt code (c64build.code) is mostly `lda #v / sta reg` pairs between raster waits; on disk it is
a script of 2-byte writes and a few tokens, and c64gen.s assembles exactly the same bytes from it on the C64:
    r v       r < $30: write v to $D000 + r;  $30 + k: write v to sprite k's pointer (bank + $3F8 + k)
    $40 L     poll the raster until line L
    $41 L     end this interrupt (or the setup), the next one at line L
    $42       the end: the last interrupt hands on to the vertical blank
gen() is the reference: the same bytes as c64build.code() (checked for every frame by test_gen.py).
"""
import c64sched as S

WAIT, IRQ, END = 0x40, 0x41, 0x42


def script(f):
    first, ops, _ = S.schedule(f)
    out = bytearray()
    w = lambda reg, v: out.extend((reg - 0xD000 if isinstance(reg, int) else 0x30 + reg[1], v & 255))
    sh = {"msb": 0, "mc": 0, "xexp": 0, "yexp": 0, "prio": 0}
    for k, r in first.items():
        for fld in sh: sh[fld] |= r[fld] << k
        w(S.REG_X + 2 * k, r["x"]); w(S.REG_Y + 2 * k, r["y"]); w(S.COLOUR + k, r["col"]); w(("ptr", k), r["ptr"])
    for fld, reg in (("msb", S.MSB), ("mc", S.MCB), ("xexp", S.XEXP), ("yexp", S.YEXP), ("prio", S.PRIO)):
        w(reg, sh[fld])
    w(S.ENA, sum(1 << k for k in first))
    w(0xD025, f["mc1"]); w(0xD026, f["mc2"]); w(0xD021, f["bg"])
    w(0xD011, 0x3B); w(0xD016, 0xD8 if f["mode"] == "multi" else 0xC8); w(0xD018, 0x08)
    for op in ops:
        if op[0] == "irq": out += bytes([IRQ, op[1]])
        elif op[0] == "wait": out += bytes([WAIT, op[1]])
        else: w(op[1], op[2])
    out.append(END)
    return bytes(out)


def gen(sc, org, bank, vbl=0x0810, nextirq=0x12, vblank=S.VBLANK):
    """The script -> the 6502, as c64gen.s does it."""
    b = bytearray(); i = 0; inch = False; plo = phi = jp = None
    pc = lambda: org + len(b)

    def link(line):
        nonlocal plo, phi
        b.extend((0xA9, 0)); plo = len(b) - 1; b.extend((0x8D, 0xFE, 0xFF))
        b.extend((0xA9, 0)); phi = len(b) - 1; b.extend((0x8D, 0xFF, 0xFF))
        b.extend((0xA9, line, 0x8D, 0x12, 0xD0, 0x85, nextirq))

    def end_chunk(line):
        nonlocal jp
        b.extend((0xAD, 0x12, 0xD0, 0xC9, line, 0x90, 4, 0x68, 0x4C)); jp = len(b); b.extend((0, 0, 0x68, 0x40))

    while True:
        t = sc[i]; i += 1
        if t < WAIT:
            v = sc[i]; i += 1
            b.extend((0xA9, v, 0x8D) + ((t, 0xD0) if t < 0x30 else (0xF8 + t - 0x30, (bank >> 8) + 3)))
        elif t == WAIT:
            b.extend((0xAD, 0x12, 0xD0, 0xC9, sc[i], 0x90, 0xF9)); i += 1
        elif t == IRQ:
            line = sc[i]; i += 1
            if inch: b.extend((0xA9, 1, 0x8D, 0x19, 0xD0))
            link(line)
            if inch: end_chunk(line)
            else: b.append(0x60)
            b[plo], b[phi] = pc() & 255, pc() >> 8
            if inch and jp is not None: b[jp], b[jp + 1] = pc() & 255, pc() >> 8; jp = None
            b.append(0x48); inch = True
        else:
            if inch: b.extend((0xA9, 1, 0x8D, 0x19, 0xD0))
            link(vblank); b[plo], b[phi] = vbl & 255, vbl >> 8
            if inch: end_chunk(vblank); b[jp], b[jp + 1] = vbl & 255, vbl >> 8
            else: b.append(0x60)
            return bytes(b)
