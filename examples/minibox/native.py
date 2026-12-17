"""minibox on the fx-7000G: a native interpreter for vm.py's bytecode, and the terminal around it.

The shell itself is prog.py's VM program (checked against shell.py in the Python VM). The native side
is the VM (pc in IY, variables at VARS), and PUTC / BS / CLS / KEY on a 24 x 10 text grid drawn with
ELIZA's band renderer and a 64-glyph minibox font.

Keys: the letters are typed without ALPHA (ELIZA's layout: A on x^-1 .. Z on 0), Ans is a space.
SHIFT, then a key, types the symbol in SHIFTED below (digits, operators, | > and so on).

    python3 examples/minibox/native.py       # build out/rom-minibox, type the test lines, compare screens
"""
import json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(HERE, os.pardir, "eliza"), os.path.join(ROOT, "tools")]
import ui as U
import shell as SH
import prog as P
from vm import OPS
from asm import Asm, CMD, DAT
import importlib.util
_spec = importlib.util.spec_from_file_location("eliza_native", os.path.join(HERE, os.pardir, "eliza", "native.py"))
EN = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(EN)
_make_rom = EN.make_rom

NCODE = 0xA220                       # the interpreter (between the jump tables and kept firmware at $B120);
BOOT = 0x8000                        # the boot hook lands here: a jump to it. The VM program is at P.CODE ($8010)
JLO, JHI = 0xA100, 0xA200            # opcode -> handler (rom1 keeps firmware at $9FD0, $A070, $B120)
GT = 0xB200                          # glyph tables by depth, then GLY
DEPTHS = U.DS + [8]
GLY = GT + 0x100 * len(DEPTHS)
GRID, KP = 0x5000, 0x5100            # 24 x 10 glyph offsets; keys down at the last scan
SAVEG = 0x5400                       # the screen kept by SAVE (less); its cursor in bank 0 $26, $27
VC, SHF = 0x61, 0x63                 # bank 1: VM carry, shift pending
VR, VSP = 0x24, 0x25                 # bank 0: the last ALU result (VM Z), VM stack pointer (low byte)
RB, CC = 0x22, 0x21                  # bank 0: the cursor's row base (24 r) and column

GLYPHS = " abcdefghijklmnopqrstuvwxyz0123456789/|$~*:=()#+<\"@[]%&;-.,'!?>_"
assert len(GLYPHS) == 64 and len(set(GLYPHS)) == 64

KEYCH = {**{n: c for c, n in zip("abcdefghijklmno", ["RECIP", "DMS", "HYP", "SIN", "COS", "TAN", "NEG", "STO",
                                                    "(", ")", "POW", "XROOT", "7", "8", "9"])},
         **{n: c for c, n in zip("pqrstuvwxyz", ["4", "5", "6", "*", "/", "1", "2", "3", "+", "-", "0"])},
         "ANS": " ", ".": ".", "EXP": ",", ":": ":"}
SHIFTED = {**{d: d for d in "0123456789"}, "*": "*", "/": "/", "+": "+", "-": "-", ".": ";", "EXP": "?",
           "ANS": "_", ":": "'", "RECIP": "|", "DMS": ">", "HYP": "~", "SIN": "<", "COS": "=", "TAN": "$",
           "NEG": "#", "STO": "\"", "(": "(", ")": ")", "POW": "@", "XROOT": "&"}
CTRL = {"DEL": P.K_DEL, "AC": P.K_AC, "EXE": P.K_EXE, "UP": P.K_UP, "DOWN": P.K_DOWN}
NAMES = ['SHIFT', 'ALPHA', 'PROG', 'LEFT', 'RIGHT', 'MODE', 'MDISP', 'GRAPH', 'RANGE', 'UP', 'DOWN', 'GT', ':',
         'ENG', 'SQRT', 'X2', 'LOG', 'LN', 'RECIP', 'DMS', 'HYP', 'SIN', 'COS', 'TAN', 'NEG', 'STO', '(', ')',
         'POW', 'XROOT', '7', '8', '9', 'DEL', 'AC', '4', '5', '6', '*', '/', '1', '2', '3', '+', '-', '0', '.',
         'EXP', 'ANS', 'EXE']


def glyph_cols(c):
    return SH.glyph_cols(c) + [0]


def gt_table(d):
    out = bytearray(256)
    for g, ch in enumerate(GLYPHS):
        for x, col in enumerate(glyph_cols(ch)):
            v = 0
            for k in range(5):
                if col >> k & 1 and 0 <= d + k < 8: v |= U.BIT[d + k]
            out[4 * g + x] = v
    return bytes(out)


def gly():
    out = bytearray(4 * GLYPHS.index("?") for _ in range(256))
    for g, ch in enumerate(GLYPHS):
        out[ord(ch)] = 4 * g
        if ch.isalpha(): out[ord(ch.upper())] = 4 * g
    return bytes(out)


def keymaps():
    """Per (strobe, KI bit): (plain, shifted) codes; SHIFT itself is marked by 1."""
    out = {}
    for code, (ko, ki) in enumerate(U.KEYTAB, 1):
        if ko not in U.STROBES: continue
        name = NAMES[code - 1]; i = U.STROBES.index(ko) * 8 + ki.bit_length() - 1
        if name == "SHIFT": out[i] = (1, 1); continue
        pl = CTRL.get(name, ord(KEYCH[name]) if name in KEYCH else 0)
        sh = CTRL.get(name, ord(SHIFTED[name]) if name in SHIFTED else 0)
        if pl or sh: out[i] = (pl, sh)
    return out


# ---------------------------------------------------------------- the interpreter

def st_ro(a, src, off, ireg=2):       # (I + off (bank 0)) <- src (bank 1)  (StRegOffsReg $80), 12 cycles
    from asm import _byte1_reg1, _byte2_reg2
    a.raw(0x80 | ireg, _byte1_reg1(off, True), _byte2_reg2(src))


# IZ stays at VARS while the VM runs (the terminal routines set it back), so a variable is one instruction:
def rv(a, dst, k): a.ld_ro(dst, k, 2)          # dst (bank 1) <- var[k (bank 0)]
def wv(a, src, k): st_ro(a, src, k)            # var[k (bank 0)] <- src (bank 1)


def nxt(a):                          # fetch and dispatch: opcode -> I0 low; handler from the JLO / JHI pages
    a.ldm(0x38, 0x38, ireg=1, bank1=False); a.ld(0x78, JLO >> 8); a.ld_io(0x16, 0, 0)
    a.ld(0x78, JHI >> 8); a.ldm(0x45, 0x45, ireg=0); a.ijmp(0x16, 0x45)


def jump(a):                         # pc <- the 16-bit operand at pc
    a.ldm(0x10, 0x11, ireg=1, bank1=False); a.movrr(0x79, 0x11); a.movrr(0x44, 0x10); a.movrr0(0x39, 0x44); nxt(a)


def ptr_plus(a, tag):
    """I0 <- ptr var[$11] + var[$12]. Clobbers $11, $14, $44, $45, $46 and the native flags."""
    rv(a, 0x46, 0x12); a.movrr0(0x14, 0x46)
    rv(a, 0x44, 0x11); a.ad(0x11, 1); rv(a, 0x45, 0x11)
    a.addrr(0x44, 0x14); a.jmp(tag, cc="C", neg=True); a.sb(0x45, 0xFF); a.label(tag)
    a.movrr0(0x38, 0x44); a.movrr0(0x14, 0x45); a.movrr(0x78, 0x14)


def emit_vm(a):
    """The VM's Z is kept as the last ALU result (VR, bank 0: zero or not), its C as VC (bank 1: 0 or 1)."""
    h = set()
    def op(name): a.label("op_" + name); h.add(name)
    def flags(): a.ld(VC, 0); a.rou(VC); a.movrr0(VR, 0x44)       # ld keeps the flags; VC <- carry

    a.label("next"); nxt(a)
    op("LDI"); a.ldm(0x10, 0x10, ireg=1, bank1=False); a.ldm(0x44, 0x44, ireg=1); wv(a, 0x44, 0x10); nxt(a)
    op("MOV"); a.ldm(0x10, 0x11, ireg=1, bank1=False); rv(a, 0x44, 0x11); wv(a, 0x44, 0x10); nxt(a)
    op("ADD"); a.ldm(0x10, 0x11, ireg=1, bank1=False); rv(a, 0x45, 0x11); a.movrr0(0x11, 0x45); a.jmp("addc")
    op("ADDI"); a.ldm(0x10, 0x11, ireg=1, bank1=False)
    a.label("addc"); rv(a, 0x44, 0x10); a.addrr(0x44, 0x11); flags(); wv(a, 0x44, 0x10); nxt(a)
    op("SUB"); a.ldm(0x10, 0x11, ireg=1, bank1=False); rv(a, 0x45, 0x11); a.movrr0(0x11, 0x45)
    rv(a, 0x44, 0x10); a.subrr(0x44, 0x11); flags(); wv(a, 0x44, 0x10); nxt(a)
    op("CMP"); a.ldm(0x10, 0x11, ireg=1, bank1=False); rv(a, 0x45, 0x11); a.movrr0(0x11, 0x45); a.jmp("cmpc")
    op("CMPI"); a.ldm(0x10, 0x11, ireg=1, bank1=False)
    a.label("cmpc"); rv(a, 0x44, 0x10); a.subrr(0x44, 0x11); flags(); nxt(a)

    op("JMP"); jump(a)
    for name, z, take_if_set in (("JZ", True, True), ("JNZ", True, False), ("JC", False, True), ("JNC", False, False)):
        op(name)
        if z: a.ad(VR, 0); a.jmp(f"{name}_t", cc="NZ", neg=take_if_set)     # VM Z set = VR zero
        else: a.sb(VC, 0); a.jmp(f"{name}_t", cc="NZ", neg=not take_if_set)
        a.adw(1, 2); nxt(a)
        a.label(f"{name}_t"); jump(a)
    op("CALL"); a.ld_io(0x10, 1, 0); a.ld_io(0x11, 1, 1); a.adw(1, 2)          # target; pc = return address
    a.movrr(0x44, 0x39); wv(a, 0x44, VSP); a.ad(VSP, 1); wv(a, 0x79, VSP); a.ad(VSP, 1)
    a.movrr(0x79, 0x11); a.movrr(0x44, 0x10); a.movrr0(0x39, 0x44); nxt(a)
    op("RET")
    a.ad(VSP, 0xFF); rv(a, 0x79, VSP); a.ad(VSP, 0xFF); rv(a, 0x44, VSP); a.movrr0(0x39, 0x44); nxt(a)

    op("LDB"); a.ldm(0x10, 0x12, ireg=1, bank1=False); ptr_plus(a, "ldb1"); a.ldm(0x44, 0x44, ireg=0)
    wv(a, 0x44, 0x10); nxt(a)
    op("STB"); a.ldm(0x10, 0x12, ireg=1, bank1=False); rv(a, 0x47, 0x10)
    ptr_plus(a, "stb1"); a.movrr0(0x15, 0x47); a.st_io(0x15, 0, 0); nxt(a)
    op("LDP"); a.ldm(0x10, 0x10, ireg=1, bank1=False); a.ldm(0x44, 0x45, ireg=1)
    wv(a, 0x44, 0x10); a.ad(0x10, 1); wv(a, 0x45, 0x10); nxt(a)
    op("ADDP"); a.ldm(0x10, 0x11, ireg=1, bank1=False)
    rv(a, 0x46, 0x11); a.movrr0(0x14, 0x46); rv(a, 0x44, 0x10); a.ad(0x10, 1); rv(a, 0x45, 0x10)
    a.addrr(0x44, 0x14); a.jmp("ap1", cc="C", neg=True); a.sb(0x45, 0xFF); a.label("ap1")
    wv(a, 0x45, 0x10); a.ad(0x10, 0xFF); wv(a, 0x44, 0x10); nxt(a)

    op("PUTC"); a.ldm(0x10, 0x10, ireg=1, bank1=False); rv(a, 0x40, 0x10); a.cal("t_put"); a.ldw(2, P.VARS); nxt(a)
    op("KEY"); a.ldm(0x17, 0x17, ireg=1, bank1=False)
    a.cal("t_key"); a.ldw(2, P.VARS); wv(a, 0x40, 0x17); nxt(a)
    op("CLS"); a.cal("t_cls"); a.ldw(2, P.VARS); nxt(a)
    op("BS"); a.cal("t_bs"); a.ldw(2, P.VARS); nxt(a)
    for name, src, dst in (("SAVE", GRID, SAVEG), ("LOAD", SAVEG, GRID)):
        op(name); a.ldw(0, src); a.ldw(2, dst - 1); a.ld(0x47, 30)
        a.label(f"{name}_1"); a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.sb(0x47, 1); a.jmp(f"{name}_1", cc="NZ")
        pairs = ((RB, 0x26), (CC, 0x27)) if name == "SAVE" else ((0x26, RB), (0x27, CC))
        for f, t in pairs: a.movrr(0x44, f); a.movrr0(t, 0x44)
        a.ldw(2, P.VARS); nxt(a)
    assert h == set(OPS)


# ---------------------------------------------------------------- the terminal

def emit_term(a):
    def zeros(): [a.ld(0x58 + k, 0) for k in range(8)]
    at = lambda: (a.movrr(0x41, RB), a.addrr(0x41, CC), a.movrr0(0x3A, 0x41), a.ld(0x7A, GRID >> 8))  # I2 = cell

    a.label("t_cls")
    zeros(); a.ldw(2, GRID - 1); a.ld(0x47, 30)
    a.label("t_cl1"); a.stm(0x58, 0x5F, ireg=2); a.sb(0x47, 1); a.jmp("t_cl1", cc="NZ")
    a.ld0(RB, 0); a.ld0(CC, 0); a.rtn()

    a.label("t_nl")                                    # newline, scrolling at the bottom
    a.ld0(CC, 0); a.ad(RB, 24); a.movrr(0x41, RB); a.sb(0x41, 240); a.jmp("t_nl1", cc="NZ", neg=True); a.rtn()
    a.label("t_nl1"); a.ld0(RB, 216)
    a.ldw(0, GRID + 24); a.ldw(2, GRID - 1); a.ld(0x47, 27)
    a.label("t_scl"); a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.sb(0x47, 1); a.jmp("t_scl", cc="NZ")
    zeros()
    for _ in range(3): a.stm(0x58, 0x5F, ireg=2)
    a.rtn()

    a.label("t_put")                                   # char in $40 (bank 1)
    a.movrr0(0x13, 0x40); a.sb(0x40, 10); a.jmp("t_nl", cc="NZ", neg=True)
    a.movrr(0x41, CC); a.sb(0x41, 24); a.jmp("t_p1", cc="NZ"); a.cal("t_nl")
    a.label("t_p1"); a.ldw(0, GLY); a.ld_ro(0x42, 0x13, 0); a.movrr0(0x13, 0x42)
    at(); a.st_io(0x13, 2, 0); a.ad(CC, 1); a.rtn()

    a.label("t_bs")
    a.movrr(0x41, CC); a.sb(0x41, 0); a.jmp("t_b1", cc="NZ")
    a.movrr(0x41, RB); a.sb(0x41, 0); a.jmp("t_b0", cc="NZ"); a.rtn()
    a.label("t_b0"); a.ad(RB, 232); a.ld0(CC, 24)
    a.label("t_b1"); a.ad(CC, 0xFF); a.ld0(0x13, 0); at(); a.st_io(0x13, 2, 0); a.rtn()

    # key: the cursor "_" in its cell (if c < 24), render, wait for a key, the cell blank again
    a.label("t_key")
    a.movrr(0x41, CC); a.sb(0x41, 24); a.jmp("t_k1", cc="NZ", neg=True)
    a.ld0(0x13, 4 * GLYPHS.index("_")); at(); a.st_io(0x13, 2, 0)
    a.label("t_k1"); a.cal("t_render"); a.cal("t_kget")
    a.movrr(0x41, CC); a.sb(0x41, 24); a.jmp("t_k2", cc="NZ", neg=True)
    a.ld0(0x13, 0); at(); a.st_io(0x13, 2, 0)
    a.label("t_k2"); a.rtn()

    # render (ELIZA's): GRID -> LCD, each band ORing two text rows' glyph tables. Uses I0, I2.
    a.label("t_render")
    a.ldw(2, GRID)
    pr = [bl if len(bl) == 2 else bl + [(bl[0][0], 8)] for bl in U.bands()]
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        for b in range(4 * half, 4 * half + 4):
            (r1, d1), (r2, d2) = pr[b]
            a.ld0(0x30, 24 * r1); a.ld0(0x31, 24 * r2); a.ld(0x47, U.COLS)
            a.label(f"t_rb{b}")
            a.ld_ro(0x56, 0x30, ireg=2); a.ld_ro(0x57, 0x31, ireg=2)
            a.movrr0(0x38, 0x56); a.ld(0x78, (GT >> 8) + DEPTHS.index(d1)); a.ldm(0x48, 0x4B, ireg=0)
            a.movrr0(0x38, 0x57); a.ld(0x78, (GT >> 8) + DEPTHS.index(d2)); a.ldm(0x18, 0x1B, ireg=0, bank1=False)
            a.orm(0x48, 0x18, 4); a.stlem(0x48, 0x4B, DAT)
            a.ad(0x30, 1); a.ad(0x31, 1); a.sb(0x47, 1); a.jmp(f"t_rb{b}", cc="NZ")
    a.rtn()

    # kget: a newly pressed key that types something -> $40. SHIFT makes the next key give its symbol.
    km = keymaps()
    a.label("t_kget")
    for s, ko in enumerate(U.STROBES): a.pst("KO", ko); a.gst_ki(0x50 + s)
    a.ldw(0, KP); a.ldm(0x18, 0x1F, ireg=0, bank1=False)
    for s in range(8): a.movrr0(0x28 + s, 0x50 + s); a.xorrr(0x50 + s, 0x18 + s); a.andrr(0x50 + s, 0x28 + s)
    a.ldw(2, KP - 1); a.stm(0x28, 0x2F, ireg=2, bank1=False)
    for i, (pl, sh) in sorted(km.items()):
        a.bit_i(0x50 + i // 8, 1 << (i % 8)); a.jmp(f"t_kn{i}", cc="NZ")
        if pl == 1: a.ld(SHF, 1); a.jmp("t_kget")
        else: a.ld(0x40, pl); a.ld(0x41, sh); a.jmp("t_kres")
        a.label(f"t_kn{i}")
    a.jmp("t_kget")
    a.label("t_kres")
    a.sb(SHF, 0); a.jmp("t_kr1", cc="NZ", neg=True)
    a.ld(SHF, 0); a.movrr0(0x13, 0x41); a.movrr(0x40, 0x13)
    a.label("t_kr1"); a.sb(0x40, 0); a.jmp("t_kget", cc="NZ", neg=True); a.rtn()


def build(name="rom-minibox"):
    a = Asm(NCODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.cal("t_cls")
    [a.ld(0x58 + k, 0) for k in range(8)]; a.ldw(2, KP - 1); a.stm(0x58, 0x5F, ireg=2)
    a.ld0(VR, 1); a.ld(VC, 0); a.ld0(VSP, P.STACK & 0xFF); a.ld(SHF, 0)
    a.ldw(1, P.CODE); a.ldw(2, P.VARS)
    a.label("A"); a.label("B")
    a.jmp("next")
    emit_vm(a); emit_term(a)
    code = a.assemble()
    assert NCODE + len(code) <= 0xB120, hex(len(code))
    prog = P.build().assemble()
    jlo = bytes(a.labels.get("op_" + OPS[k - 1], 0) & 0xFF if k else 0 for k in range(len(OPS) + 1))
    jhi = bytes(a.labels.get("op_" + OPS[k - 1], 0) >> 8 if k else 0 for k in range(len(OPS) + 1))
    gt = b"".join(gt_table(d) for d in DEPTHS)
    assert P.CODE + len(prog) <= 0x9FD0, hex(len(prog))
    dst = _make_rom(name, [(BOOT, bytes([0x70, NCODE >> 8, NCODE & 0xFF])), (NCODE, code), (P.CODE, prog), (JLO, jlo), (JHI, jhi), (GT, gt), (GLY, gly())])
    with open(os.path.join(dst, "keys.json"), "w") as f:      # the emulator page: typed symbols -> SHIFT, key
        json.dump(keys_json(), f, sort_keys=True)
    return dst, a.labels, len(code), len(prog)


def keys_json():
    """Every character minibox types with SHIFT, as the emulator's key codes (keyboard.pas order)."""
    code = lambda n: NAMES.index(n) + 1
    out = {c: [code("SHIFT"), code(n)] for n, c in SHIFTED.items() if c not in KEYCH.values()}
    out.update({c: [code(n)] for n, c in KEYCH.items() if not c.isalpha()})
    return out


# ---------------------------------------------------------------- typing, checking, recording

RAWKEY = {P.K_EXE: "EXE", P.K_AC: "AC", P.K_DEL: "DEL", P.K_UP: "UP", P.K_DOWN: "DOWN"}


def keys_for(line):
    if isinstance(line, list):          # raw keys
        return "".join(f"press {RAWKEY[k]}\n" if k in RAWKEY else keys_for(chr(k))[:-len("press EXE\n")]
                       for k in line)
    out = ""
    for ch in line:
        k = next((n for n, c in KEYCH.items() if c == ch), None)
        if k: out += f"press {k}\n"
        else: out += f"press SHIFT\npress {next(n for n, c in SHIFTED.items() if c == ch)}\n"
    return out + "press EXE\n"


def fxbench(dst, labels, script, tag):
    p = os.path.join(ROOT, "out", f"minibox-{tag}.txt"); open(p, "w").write(script)
    return subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, p], capture_output=True, text=True,
                          env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")).stderr


def check(lines=P.TESTS):
    from PIL import Image
    dst, labels, n, m = build()
    shot = os.path.join(ROOT, "out", "minibox.pgm")
    sc = "wait 2000\nscale 1\n"
    for k, q in enumerate(lines): sc += keys_for(q) + f"wait 8000\nshot {shot}.{k}\n"
    fxbench(dst, labels, sc, "check")
    ok = 0
    for k in range(len(lines)):
        img = (np.array(Image.open(f"{shot}.{k}")) < 128).astype(np.uint8)[:64, :96]
        want = P.model_term(lines[:k + 1]).image()
        d = int((img != want).sum())
        if d:
            print(f"after {lines[k]!r}: {d} pixels differ"); print_img(img); print_img(want); break
        ok += 1
    print(f"{ok} of {len(lines)} screens match the model; interpreter {n} bytes, program {m} bytes")
    return ok == len(lines)


def check_edit():
    """DEL and AC while typing, also back across a wrapped row: the screen must be as if typed cleanly."""
    from PIL import Image
    dst, labels, _, _ = build()
    shot = os.path.join(ROOT, "out", "minibox-edit.pgm")
    sc = "wait 2000\nscale 1\n" + keys_for("ecxo").replace("press EXE\n", "") + "press DEL\npress DEL\n"
    sc += keys_for("ho hi") + "wait 1500\n"
    sc += keys_for("cat /home/casio/fruit | grep").replace("press EXE\n", "") + "press AC\n" + keys_for("pwd")
    sc += f"wait 1500\nshot {shot}\n"
    fxbench(dst, labels, sc, "edit")
    img = (np.array(Image.open(shot)) < 128).astype(np.uint8)[:64, :96]
    ok = not (img != P.model_term(["echo hi", "pwd"]).image()).any()
    print("editing", "matches the model" if ok else "differs"); return ok


def print_img(img):
    for y in range(0, 64, 2):
        print("".join(" ▀▄█"[img[y, x] + 2 * img[y + 1, x]] for x in range(96)))


def record_gif(path, lines=SH.SESSION, ms=40):
    from PIL import Image
    dst, labels, _, _ = build("rom-minibox-gif")
    rec = os.path.join(ROOT, "out", "minibox-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = f"wait 2000\nscale 3\nhold {ms}\ngap {ms}\nwait 300\nrecord {rec} 40\nwait 1500\n"
    sc += "".join(keys_for(q) + "wait 2500\n" for q in lines) + "record off\n"
    fxbench(dst, labels, sc, "rec")
    frames, durs = [], []
    for f in sorted(os.listdir(rec)):
        im = Image.open(os.path.join(rec, f)).convert("L")
        if frames and im.tobytes() == frames[-1].tobytes(): durs[-1] += 40
        else: frames.append(im); durs.append(40)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durs, loop=0)
    return len(frames)


if __name__ == "__main__":
    check(); check_edit()
