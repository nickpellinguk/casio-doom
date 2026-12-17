"""ELIZA on the fx-7000G: the native terminal (text grid, LCD, keys, chat loop) around native.py's engine.

    python3 examples/eliza/term.py          # build out/rom-eliza, type the CACM conversation, compare
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import native as N
import ui as U
import rom as R
from native import Asm, CMD, DAT, CODE, ROOT, LINE, RESP, GREET, GRID, VARS, NLEN, BCDT

GT = 0x2800                          # glyph tables by depth (7 pages), then GLY, KMAP
DEPTHS = U.DS + [8]
GLY, KMAPT = 0x2F00, 0x2F80
KP, EB = VARS + 0x10, VARS + 0x20    # keys down last scan; the echoed line (n, "> ", chars)
ROW7 = GRID + 24 * (U.TROWS - 1)


def pairs():
    return [bl if len(bl) == 2 else bl + [(bl[0][0], 8)] for bl in U.bands()]


def gly():
    out = bytearray(4 * (ord("?") - 32) for _ in range(128))
    for c in U.FONT_SRC: out[ord(c)] = 4 * (ord(c) - 32)
    return bytes(out)


def zeros(a): [a.ld(0x58 + k, 0) for k in range(8)]


def emit_ui(a):
    # scroll: rows 1..7 up one, row 7 blank
    a.label("u_scroll")
    a.ldw(0, GRID + 24); a.ldw(2, GRID - 1); a.ld(0x47, 21)
    a.label("u_scl"); a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.sb(0x47, 1); a.jmp("u_scl", cc="NZ")
    zeros(a)
    for _ in range(3): a.stm(0x58, 0x5F, ireg=2)
    a.rtn()

    # putc: char in $40 at row 7, column COL ($20, bank 0); COL += 1
    a.label("u_putc")
    a.movrr0(0x38, 0x40); a.ld(0x78, GLY >> 8); a.ldm(0x40, 0x40, ireg=0)
    a.ld(0x41, (ROW7 - 1) & 0xFF); a.addrr(0x41, 0x20); a.movrr0(0x3A, 0x41); a.ld(0x7A, (ROW7 - 1) >> 8)
    a.st_inc(0x40, 2); a.ad(0x20, 1); a.rtn()

    # say: IY -> n, chars. A new transcript line, word-wrapped. I $21, N $22, J $23, L $24 (bank 0)
    a.label("u_say")
    a.ld0(0x21, 0); a.ld_ro(0x41, 0x21, ireg=1); a.movrr0(0x22, 0x41)
    a.ld0(0x21, 1); a.cal("u_scroll"); a.ld0(0x20, 0)
    a.label("u_sw")
    a.movrr(0x41, 0x22); a.subrr(0x41, 0x21); a.jmp("u_sret", cc="C")
    a.ld_ro(0x40, 0x21, ireg=1); a.sb(0x40, 32); a.jmp("u_swd", cc="NZ"); a.ad(0x21, 1); a.jmp("u_sw")
    a.label("u_swd"); a.movrr(0x44, 0x21); a.movrr0(0x23, 0x44)
    a.label("u_sl")
    a.movrr(0x41, 0x22); a.subrr(0x41, 0x23); a.jmp("u_se", cc="C")
    a.ld_ro(0x45, 0x23, ireg=1); a.sb(0x45, 32); a.jmp("u_se", cc="NZ", neg=True)
    a.ad(0x23, 1); a.jmp("u_sl")
    a.label("u_se")
    a.movrr(0x46, 0x23); a.subrr(0x46, 0x21); a.movrr0(0x24, 0x46)
    a.movrr(0x47, 0x20); a.sb(0x47, 0); a.jmp("u_sc", cc="NZ", neg=True)
    a.sb(0x47, 0xFF); a.addrr(0x47, 0x24); a.sb(0x47, U.COLS + 1); a.jmp("u_sfit", cc="C")
    a.cal("u_scroll"); a.ld0(0x20, 0); a.jmp("u_sc")
    a.label("u_sfit"); a.ad(0x20, 1)
    a.label("u_sc")
    a.movrr(0x41, 0x23); a.subrr(0x41, 0x21); a.jmp("u_sw", cc="NZ", neg=True)
    a.movrr(0x47, 0x20); a.sb(0x47, U.COLS); a.jmp("u_sc2", cc="NZ")
    a.cal("u_scroll"); a.ld0(0x20, 0)
    a.label("u_sc2"); a.ld_ro(0x40, 0x21, ireg=1); a.cal("u_putc"); a.ad(0x21, 1); a.jmp("u_sc")
    a.label("u_sret"); a.rtn()

    # inrows: rows 8, 9 = "> " + the line's last 45 characters + "_"
    a.label("u_inrows")
    zeros(a); a.ldw(2, GRID + 24 * U.TROWS - 1)
    for _ in range(6): a.stm(0x58, 0x5F, ireg=2)
    a.ldw(2, GRID + 24 * U.TROWS - 1); a.ld(0x40, 4 * (ord(">") - 32)); a.st_inc(0x40, 2); a.ld(0x40, 0); a.st_inc(0x40, 2)
    a.ldw(0, NLEN); a.ldm(0x41, 0x41, ireg=0); a.ldw(0, NLEN); a.ldm(0x44, 0x44, ireg=0)
    a.sb(0x41, U.INSHOW + 1); a.jmp("u_ir1", cc="C")
    a.sb(0x41, 0xFF); a.movrr0(0x39, 0x41); a.ld(0x44, U.INSHOW); a.jmp("u_ir2")
    a.label("u_ir1"); a.ld0(0x39, LINE & 0xFF)
    a.label("u_ir2"); a.ld(0x79, LINE >> 8)
    a.sb(0x44, 0); a.jmp("u_ir3", cc="NZ", neg=True)
    a.label("u_irl")
    a.ldm(0x40, 0x40, ireg=1); a.movrr0(0x38, 0x40); a.ld(0x78, GLY >> 8); a.ldm(0x40, 0x40, ireg=0)
    a.st_inc(0x40, 2); a.sb(0x44, 1); a.jmp("u_irl", cc="NZ")
    a.label("u_ir3"); a.ld(0x40, 4 * (ord("_") - 32)); a.st_inc(0x40, 2); a.rtn()

    # render: GRID -> LCD, cell by cell, each band ORing two text rows' glyph tables
    a.label("u_render")
    a.ldw(1, GRID)
    pr = pairs()
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        for b in range(4 * half, 4 * half + 4):
            (r1, d1), (r2, d2) = pr[b]
            a.ld0(0x30, 24 * r1); a.ld0(0x31, 24 * r2); a.ld(0x47, U.COLS)
            a.label(f"u_rb{b}")
            a.ld_ro(0x56, 0x30, ireg=1); a.ld_ro(0x57, 0x31, ireg=1)
            a.movrr0(0x38, 0x56); a.ld(0x78, (GT >> 8) + DEPTHS.index(d1)); a.ldm(0x48, 0x4B, ireg=0)
            a.movrr0(0x38, 0x57); a.ld(0x78, (GT >> 8) + DEPTHS.index(d2)); a.ldm(0x10, 0x13, ireg=0, bank1=False)
            a.orm(0x48, 0x10, 4); a.stlem(0x48, 0x4B, DAT)
            a.ad(0x30, 1); a.ad(0x31, 1); a.sb(0x47, 1); a.jmp(f"u_rb{b}", cc="NZ")
    a.rtn()

    # kget: wait for a newly pressed key that types something; its code in $40
    km = U.kmap()
    a.label("u_kget")
    for s, ko in enumerate(U.STROBES): a.pst("KO", ko); a.gst_ki(0x50 + s)
    a.ldw(0, KP); a.ldm(0x10, 0x17, ireg=0, bank1=False)
    for s in range(8): a.movrr0(0x18 + s, 0x50 + s); a.xorrr(0x50 + s, 0x10 + s); a.andrr(0x50 + s, 0x18 + s)
    a.ldw(2, KP - 1); a.stm(0x18, 0x1F, ireg=2, bank1=False)
    for i in range(64):
        if not km[i]: continue
        a.bit_i(0x50 + i // 8, 1 << (i % 8)); a.jmp(f"u_kn{i}", cc="NZ"); a.ld(0x40, km[i]); a.rtn(); a.label(f"u_kn{i}")
    a.jmp("u_kget")


def build(name="rom-eliza"):
    rom = R.Rom()
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.cal("einit")
    zeros(a); a.ldw(2, GRID - 1); a.ld(0x47, 30)
    a.label("gz"); a.stm(0x58, 0x5F, ireg=2); a.sb(0x47, 1); a.jmp("gz", cc="NZ")
    a.ldw(2, KP - 1); a.stm(0x58, 0x5F, ireg=2)
    a.ldw(2, NLEN - 1); a.st_inc(0x58, 2)
    a.ldw(1, GREET); a.cal("u_say")
    a.label("A")
    a.label("main")
    a.cal("u_inrows"); a.cal("u_render")
    a.label("B")
    a.cal("u_kget")
    a.ldw(0, NLEN); a.ldm(0x41, 0x41, ireg=0)
    a.sb(0x40, U.K_DEL); a.jmp("kdel", cc="NZ", neg=True)
    a.sb(0x40, U.K_AC - U.K_DEL); a.jmp("kac", cc="NZ", neg=True)
    a.sb(0x40, U.K_EXE - U.K_AC); a.jmp("kexe", cc="NZ", neg=True)
    a.sb(0x40, -U.K_EXE & 0xFF)
    a.sb(0x41, U.INMAX); a.jmp("main", cc="C", neg=True); a.sb(0x41, -U.INMAX & 0xFF)
    a.movrr0(0x38, 0x41); a.ld(0x78, LINE >> 8); a.movrr0(0x10, 0x40); a.st_io(0x10, 0, 0)
    a.sb(0x41, 0xFF)
    a.label("kset"); a.ldw(2, NLEN - 1); a.st_inc(0x41, 2); a.jmp("main")
    a.label("kdel"); a.sb(0x41, 0); a.jmp("main", cc="NZ", neg=True); a.sb(0x41, 1); a.jmp("kset")
    a.label("kac"); a.ld(0x41, 0); a.jmp("kset")
    a.label("kexe")
    a.sb(0x41, 0); a.jmp("main", cc="NZ", neg=True)
    a.ldw(0, NLEN); a.ldm(0x42, 0x42, ireg=0); a.sb(0x42, 0xFE)
    a.ldw(2, EB - 1); a.st_inc(0x42, 2); a.ld(0x43, ord(">")); a.st_inc(0x43, 2); a.ld(0x43, 32); a.st_inc(0x43, 2)
    a.ldw(0, LINE)
    a.label("ecp"); a.ldm(0x43, 0x43, ireg=0); a.st_inc(0x43, 2); a.sb(0x41, 1); a.jmp("ecp", cc="NZ")
    a.ldw(1, EB); a.cal("u_say")
    a.cal("resp")
    a.ldw(1, RESP); a.cal("u_say")
    a.ld(0x41, 0); a.jmp("kset")
    N.emit_engine(a); N.emit_init(a); emit_ui(a)
    code = a.assemble()
    gt = b"".join(U.gt_table(d) for d in DEPTHS)
    dst = N.make_rom(name, [(CODE, code), (0, rom.data), (BCDT, N.bcd_table()), (GT, gt), (GLY, gly()),
                            (KMAPT, U.kmap())])
    return dst, a.labels, len(code)


KEYNAME = {**{c: n for c, n in zip("ABCDEFGHIJKLMNO", ["RECIP", "DMS", "HYP", "SIN", "COS", "TAN", "NEG", "STO",
                                                       "(", ")", "POW", "XROOT", "7", "8", "9"])},
           **{c: n for c, n in zip("PQRSTUVWXYZ", ["4", "5", "6", "*", "/", "1", "2", "3", "+", "-", "0"])},
           " ": "ANS", ".": ".", ",": "EXP", "'": ":"}


def keys_for(line):
    return "".join(f"press {KEYNAME[c]}\n" for c in line if c in KEYNAME) + "press EXE\nwait 400\n"


def model_screen(lines):
    m, t = R.Machine(R.Rom()), U.Term()
    t.say(m.rom.greeting if hasattr(m, "rom") else R.Rom().greeting)
    for q in lines:
        t.say("> " + q); t.say(m.response(q))
    return t


def check(lines, shotname="eliza.pgm"):
    """Type the lines on the native ROM; compare the LCD with the model terminal after each."""
    from PIL import Image
    dst, labels, n = build()
    shot = os.path.join(ROOT, "out", shotname); bad = 0
    sc = "wait 2500\npress AC\nwait 500\nscale 1\n"
    for k, q in enumerate(lines):
        sc += keys_for(q) + f"shot {shot}.{k}\n"
    p = os.path.join(ROOT, "out", "eliza-play.txt"); open(p, "w").write(sc)
    err = subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, p], capture_output=True, text=True,
                         env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")).stderr
    for k in range(len(lines)):
        img = (np.array(Image.open(f"{shot}.{k}")) < 128).astype(np.uint8)[:64, :96]
        want = model_screen(lines[:k + 1]).image()
        d = int((img != want).sum()); bad += d > 0
        if d: print(f"  after line {k}: {d} pixels differ"); print_img(img); print_img(want); bad = len(lines) - k; break
    print(f"{len(lines) - bad} of {len(lines)} screens match the model; code {n} bytes")
    return bad


def print_img(img):
    for y in range(0, 64, 2):
        print("".join(" ▀▄█"[img[y, x] + 2 * img[y + 1, x]] for x in range(96)))


if __name__ == "__main__":
    import eliza as E
    check([R.to_upper_input(q) for q, _ in E.CACM])


def record_gif(path, lines, ms=40):
    """Type the lines in fxbench, recording; keep each distinct screen with its time on screen."""
    from PIL import Image
    dst, labels, _ = build("rom-eliza-gif")
    rec = os.path.join(ROOT, "out", "eliza-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = f"wait 2500\npress AC\nscale 3\nhold {ms}\ngap {ms}\nwait 300\nrecord {rec} 40\nwait 1500\n"
    sc += "".join(keys_for(q).replace("wait 400", "wait 2500") for q in lines) + "record off\n"
    p = os.path.join(ROOT, "out", "eliza-rec.txt"); open(p, "w").write(sc)
    subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, p], capture_output=True,
                   env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}"))
    frames, durs = [], []
    for f in sorted(os.listdir(rec)):
        im = Image.open(os.path.join(rec, f)).convert("L")
        if frames and im.tobytes() == frames[-1].tobytes(): durs[-1] += 40
        else: frames.append(im); durs.append(40)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durs, loop=0)
    return len(frames)
