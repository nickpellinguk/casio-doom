"""Binface Karate on the fx-7000G: the native build of nmodel.py.

Everything runs in the 2 KB of RAM: the frame buffer (8 bands of 160 bytes, $4000-$44FF) and the
CPU stack above; the game's state lives in bank-0 registers $10-$35. Each tick: read the keys, run
the game (the player, the opponent's AI, the moves and hits, the soundbite battle), then draw the
street, the two fighters, the HUD or the text strip, and send the frame to the LCD.

    python3 examples/binface/native.py           # build out/rom-binface and check it against nmodel.py
    python3 examples/binface/native.py gif       # record the calculator playing (a scripted player)
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import numpy as np
import nmodel as N, game as G
from asm import Asm, CMD, DAT
import extrom as X, drawkernel as D

HOOK, CODE = 0x7138, 0x1800
FB = 0x4000
STRIDE, XOFF = N.STRIDE, N.XOFF

# ---------------------------------------------------------------- registers
# bank 0 state
KA, KB, MODE, TT, TTI, SCROLL, ROUND, MI = range(0x10, 0x18)
CF = dict(X=0x18, HP=0x19, POSE=0x1A, MOVE=0x1B, T=0x1C, STUN=0x1D, BLOCK=0x1E, WALK=0x1F)
FF = {k: v + 8 for k, v in CF.items()}
QUIET, NB, BSTART, SK, KIND, OPT0, OPT1, OPT2 = range(0x28, 0x30)
RIGHT, CHOSEN, END = 0x30, 0x31, 0x32
TSTR, TLINE, TX = 0x33, 0x34, 0x35          # text routine arguments
Z0, Z1 = 0x36, 0x37                         # bank-0 temps
# bank 1
T, U, V, W_ = 0x57, 0x56, 0x55, 0x54        # temps
RNGL, RNGH = 0x70, 0x71
SPL_, SPH_ = 0x74, 0x75                     # the key script pointer (test builds)
CNTL, CNTH = 0x72, 0x73                     # ticks left (test builds)

TICK = 91000                                # cycles a tick: 10 ticks a second at 910 kHz
UNIT = 350                                  # cycles one PACE unit costs, measured
FRAME = [13560, 63940, 98090, 71390, 35740, 75000]     # mean cycles of each mode's frame (title .. end), measured
PACE = [min(255, max(0, (TICK - f) // UNIT)) for f in FRAME]
POP = {True: (0x60, 0x61), False: (0x62, 0x63)}     # bank-1 (string, life) of the Count's / foe's damage number
_n = [0]


def L(p="l"):
    _n[0] += 1; return f"_{p}{_n[0]}"


# ---------------------------------------------------------------- small helpers
def mv00(a, d0, s0): a.movrr(T, s0); a.movrr0(d0, T)


def set_i(a, ireg, lo1, hi1):
    """I<ireg> <- bank-1 (lo1, hi1)."""
    a.movrr0(0x38 + ireg, lo1); a.movrr0(Z0, hi1); a.movrr(0x78 + ireg, Z0)


def jcmp(a, r0, op, imm, lab):
    """Jump to lab if bank-0 r0 op imm (unsigned)."""
    a.movrr(T, r0)
    if op == "lt": a.sb(T, imm); a.jmp(lab, cc="C")
    elif op == "ge": a.sb(T, imm); a.jmp(lab, cc="C", neg=True)
    elif op == "le": a.sb(T, imm + 1); a.jmp(lab, cc="C")
    elif op == "gt": a.sb(T, imm + 1); a.jmp(lab, cc="C", neg=True)
    elif op == "eq": a.sb(T, imm); a.jmp(lab, cc="NZ", neg=True)
    elif op == "ne": a.sb(T, imm); a.jmp(lab, cc="NZ")
    else: raise ValueError(op)


def jz(a, r0, lab): a.movrr(T, r0); a.an(T, 0xFF); a.jmp(lab, cc="NZ", neg=True)
def jnz(a, r0, lab): a.movrr(T, r0); a.an(T, 0xFF); a.jmp(lab, cc="NZ")
def jbit(a, r0, m, lab): a.movrr(T, r0); a.an(T, m); a.jmp(lab, cc="NZ")
def jnbit(a, r0, m, lab): a.movrr(T, r0); a.an(T, m); a.jmp(lab, cc="NZ", neg=True)


def tab(a, d1, base, idx0):
    """bank-1 d1 <- ROM[base + bank-0 idx0]."""
    a.ldw(0, base); a.ld_ro(d1, idx0, 0)


# ---------------------------------------------------------------- ROM data
def rom_tables():
    data = N.rom_data()
    t = {}
    t["SU"] = bytes(N.SU[m] for m in (1, 2, 3)); t["DUR"] = bytes(N.DUR[m] for m in (1, 2, 3))
    t["HIGH"] = bytes(int(N.HIGHMOVE[m]) for m in (1, 2, 3)); t["MPOSE"] = bytes(N.MOVE_POSE[m] for m in (1, 2, 3))
    t["CREACH"] = bytes(N.C_REACH[m] for m in (1, 2, 3)); t["CDMG"] = bytes(N.C_DMG[m] for m in (1, 2, 3))
    t["FREACH"] = bytes(v for o in N.OPP for v in o["reach"]); t["FDMG"] = bytes(v for o in N.OPP for v in o["dmg"])
    t["SPEED"] = bytes(o["speed"] for o in N.OPP); t["ATTACK"] = bytes(o["attack"] for o in N.OPP)
    t["BLOCKP"] = bytes(o["block"] for o in N.OPP); t["MOVES"] = bytes(v for o in N.OPP for v in o["moves"])
    t["MARKS"] = bytes(N.MARKS + [0]); t["R3"] = bytes([0, 3, 6, 9, 12]); t["R8"] = bytes([0, 8, 16, 24])
    t["R4"] = bytes([0, 4, 8, 12])
    t["PACE"] = bytes(PACE)
    # the timer: band bytes for 17 * (PICK - j) // PICK black rows, rows 0-16, from the bottom
    tb = bytearray()
    for j in range(N.PICK):
        n = 17 * (N.PICK - j) // N.PICK
        tb += bytes(N.rows_mask(17 - n, 17, b) for b in range(3))
    t["TIMER"] = bytes(tb)
    # strings
    strs = []
    def sid(s):
        if s not in strs: strs.append(s)
        return strs.index(s)
    ids = {}
    ids["HEAD"] = [sid(f"{o['name']}: {N.KINDS[k]}") for o in N.OPP for k in range(4)]          # round*4 + kind
    ids["BITE"] = [sid(o["bites"][k][1 + j]) for o in N.OPP for k in range(4) for j in range(2)]  # (round*4+kind)*2+j
    ids["REPLY"] = [sid(N.reply_text(i)) for i in range(12)]
    ids["ROUNDB"] = [sid(f"   ROUND {i + 1}: {o['name']}") for i, o in enumerate(N.OPP)]
    ids["TAG"] = [sid(o["tag"]) for o in N.OPP]
    for k, s in [("COUNT", "COUNT"), ("CB", "COUNT BINFACE:"), ("DOTS", "..."), ("NAILED", "  NAILED IT!"),
                 ("OOF", "  OOF."), ("BINTHERE", " BIN THERE, DONE THAT."), ("BINNED", "  THE COUNT IS BINNED."),
                 ("N1", "1"), ("N2", "2"), ("N3", "3")]:
        ids[k] = sid(s)
    dmgs = {15, 30} | set(N.C_DMG.values()) | {d for o in N.OPP for d in o["dmg"]}
    ids["DMG"] = [sid(f"-{d}") if d in dmgs else 0 for d in range(31)]
    ids["END"] = [sid(l) for p in N.ENDING for l in p]
    for k in ("HEAD", "BITE", "REPLY", "ROUNDB", "TAG", "DMG", "END"): t["S_" + k] = bytes(ids[k])
    t["TAGX"] = bytes(N.W - 1 - 4 * len(o["tag"]) for o in N.OPP)
    return data, t, strs, ids


# ---------------------------------------------------------------- instructions asm.py lacks (same ALU numbering)
def orrr(a, d1, s0): a._xreg(0x06, d1, s0, hi7=False)      # d(bank1) |= s(bank0)
def or1(a, r1, imm): a._reg_imm(0x06, r1, imm)               # bank-1 OR immediate


def add16(a, d1, val):
    """bank-1 pair d1, d1+1 += val (uses bank-0 $0A/$0B: array ops pair registers with equal low bits)."""
    assert d1 & 7 == 2
    a.ld0(0x0A, val & 0xFF); a.ld0(0x0B, (val >> 8) & 0xFF); a.addm(d1, 0x0A, 2)


def cp16(a, d1, s1):
    for k in (0, 1): a.movrr0(Z0, s1 + k); a.movrr(d1 + k, Z0)


# ---------------------------------------------------------------- the build
class Layout:
    """First-fit placement of ROM blobs into the free spans."""
    def __init__(s, code_size):
        s.free = [(0x0010, CODE), (CODE + code_size, 0x4000)] + X.high_free()
        s.blobs = []

    def put(s, b):
        for i, (lo, hi) in enumerate(s.free):
            if hi - lo >= len(b):
                s.free[i] = (lo + len(b), hi); s.blobs.append((lo, b)); return lo
        raise MemoryError(f"no room for {len(b)} bytes; free {[hex(h - l) for l, h in s.free]}")

    def left(s): return sum(h - l for l, h in s.free)


def build(keys=None, stop_after=None, delay=0, name="rom-binface"):
    data, t, strs, ids = rom_tables()
    size = 0
    for pass_ in (0, 1):
        lay = Layout(size); A = {}
        spa = [lay.put(data["spr"][w, p]) for w in N.CAST for p in N.POSES]
        A["SPL"] = lay.put(bytes(x & 0xFF for x in spa)); A["SPH"] = lay.put(bytes(x >> 8 for x in spa))
        A["BG"] = lay.put(data["bg"]); A["TITLE"] = lay.put(data["title"])
        used = sorted({N.GLYPHS.index(c) for st in strs for c in st})          # only the glyphs the text uses
        A["FONT"] = lay.put(b"".join(data["font"][18 * i:18 * i + 18] for i in used))
        gl = [A["FONT"] + 18 * (used.index(i) if i in used else 0) for i in range(len(N.GLYPHS))]
        A["GLL"] = lay.put(bytes(x & 0xFF for x in gl)); A["GLH"] = lay.put(bytes(x >> 8 for x in gl))
        sa = [lay.put(s.encode() + b"\0") for s in strs]
        A["STRL"] = lay.put(bytes(x & 0xFF for x in sa)); A["STRH"] = lay.put(bytes(x >> 8 for x in sa))
        for k, v in t.items(): A[k] = lay.put(v)
        if keys is not None:
            runs = []
            for k in keys:
                if runs and runs[-1][1] == k and runs[-1][0] < 255: runs[-1][0] += 1
                else: runs.append([1, k])
            A["KEYS"] = lay.put(b"".join(bytes([c, k & 0x3F, (k >> 6) & 7]) for c, k in runs))
        a = Asm(CODE)
        emit_all(a, A, ids, keys is not None, stop_after, delay)
        code = a.assemble()
        if len(code) == size: break
        size = len(code)
        if pass_: raise RuntimeError("code size moved")
    dst = make_rom(code, lay, name)
    return a, dst, len(code), lay.left()


def make_rom(code, lay, name):
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    X.wipe(rom1)
    X.place(rom1, [(CODE, code)] + lay.blobs)
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst


# ---------------------------------------------------------------- the main loop
def emit_all(a, A, ids, scripted, stop_after, delay):
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    for r in range(0x10, 0x36): a.ld0(r, 0)
    a.ld0(CHOSEN, 255)
    a.ld(RNGL, 0xE1); a.ld(RNGH, 0xAC)
    if scripted:
        a.ld(SPL_, A["KEYS"] & 0xFF); a.ld(SPH_, A["KEYS"] >> 8)
        a.ld(CNTL, stop_after & 0xFF); a.ld(CNTH, stop_after >> 8); a.ld(0x76, 0)
    a.label("loop")
    a.label("A")
    emit_keys(a, scripted)
    a.cal("tick")
    a.cal("render")
    a.cal("lcd")
    a.label("B")
    # pacing: PACE[mode] units of 16 inner loops, so that every mode runs at about 10 ticks a second
    tab(a, 0x50, A["PACE"], MODE); a.an(0x50, 0xFF); a.jmp("paced", cc="NZ", neg=True)
    a.label("dl"); a.ld(0x51, 16); a.label("di")
    a.sb(0x51, 1); a.jmp("di", cc="NZ"); a.sb(0x50, 1); a.jmp("dl", cc="NZ")
    a.label("paced")
    if scripted:
        a.sb(CNTL, 1); a.jmp("go", cc="C", neg=True); a.sb(CNTH, 1)
        a.label("go")
        a.movrr0(Z0, CNTL); a.movrr(T, Z0); a.movrr0(Z1, CNTH); orrr(a, T, Z1); a.jmp("loop", cc="NZ")
        a.label("halt"); a.jmp("halt")
    a.jmp("loop")
    emit_rng(a); emit_mod3(a)
    emit_start_fight(a); emit_tick(a, ids)
    emit_act(a, A, CF, FF, True, "act_c"); emit_act(a, A, FF, CF, False, "act_f")
    emit_control(a); emit_ai(a, A); emit_soundbite(a, A)
    emit_render(a, A, ids)
    emit_blit(a, A); emit_text(a, A); emit_fills(a, A); emit_hud(a, A, ids); emit_lcd(a, A); emit_rowops(a)


def emit_keys(a, scripted):
    if scripted:                                        # runs of (count, KA, KB) from ROM
        have = L()
        a.an(0x76, 0xFF); a.jmp(have, cc="NZ")
        set_i(a, 0, SPL_, SPH_)
        a.ldm(0x50, 0x52, ireg=0)
        a.movrr0(Z0, 0x50); a.movrr(0x76, Z0); a.movrr0(KA, 0x51); a.movrr0(KB, 0x52)
        a.movrr(SPL_, 0x38); a.movrr0(Z0, 0x78); a.movrr(SPH_, Z0)
        a.label(have)
        a.sb(0x76, 1)
        return
    a.pst("KO", 0x44); a.gst_ki(T); a.an(T, 0x78); a.rod(T); a.rod(T); a.rod(T)
    a.pst("KO", 0x42); a.gst_ki(U)
    n1, n2 = L(), L()
    a.movrr0(Z1, U); a.movrr(V, Z1); a.an(V, 0x08); a.jmp(n1, cc="NZ", neg=True); or1(a, T, N.K_EXE)
    a.label(n1)
    a.movrr(V, Z1); a.an(V, 0x01); a.jmp(n2, cc="NZ", neg=True); or1(a, T, N.K_SH)
    a.label(n2)
    a.movrr0(KA, T)
    a.pst("KO", 0x82); a.gst_ki(T); a.an(T, 0x07); a.movrr0(KB, T)


def emit_rng(a):
    """rng: one LFSR step; the low byte in bank-1 T and bank-0 Z1."""
    a.label("rng")
    nx = L()
    a.clc(); a.rod(RNGH); a.rod(RNGL); a.jmp(nx, cc="C", neg=True); a.xr(RNGH, 0xB4)
    a.label(nx)
    a.movrr0(Z1, RNGL); a.movrr(T, Z1); a.rtn()


def emit_mod3(a):
    """mod3: bank-0 Z1 <- Z1 mod 3."""
    a.label("mod3")
    lp, done = L(), L()
    a.label(lp)
    a.movrr(T, Z1); a.sb(T, 3); a.jmp(done, cc="C"); a.movrr0(Z1, T); a.jmp(lp)
    a.label(done); a.rtn()


# ---------------------------------------------------------------- the rules
def busy_jump(a, P, lab):
    jnz(a, P["MOVE"], lab); jnz(a, P["STUN"], lab); jnz(a, P["BLOCK"], lab); jz(a, P["HP"], lab)


def emit_act(a, A, P, Q, is_count, name):
    a.label(name)
    nost, alive, nomove, noblk, nowalk, ret = L(), L(), L(), L(), L(), L()
    jz(a, P["STUN"], nost)
    a.ad(P["STUN"], 0xFF)
    a.ld0(P["POSE"], N.HIT); jnz(a, P["HP"], ret)
    a.ld0(P["POSE"], N.DOWN); a.rtn()
    a.label(nost)
    jnz(a, P["HP"], alive)
    a.ld0(P["POSE"], N.DOWN); a.rtn()
    a.label(alive)
    jz(a, P["MOVE"], nomove)
    a.movrr(T, P["MOVE"]); a.sb(T, 1); a.movrr0(Z0, T)       # idx = move - 1
    tab(a, U, A["SU"], Z0); a.movrr0(0x0F, U)                 # su in $0F
    pe, nohit = L(), L()
    a.ld0(P["POSE"], N.ST)
    a.movrr(T, P["T"]); a.subrr(T, 0x0F); a.jmp(pe, cc="C")
    tab(a, T, A["MPOSE"], Z0); a.movrr0(P["POSE"], T)
    a.label(pe)
    a.movrr(T, P["T"]); a.subrr(T, 0x0F); a.jmp(nohit, cc="NZ")
    if is_count:
        tab(a, V, A["CREACH"], Z0); tab(a, W_, A["CDMG"], Z0)
    else:
        tab(a, T, A["R3"], ROUND); a.addrr(T, Z0); a.movrr0(Z1, T)       # round*3 + idx
        tab(a, V, A["FREACH"], Z1); tab(a, W_, A["FDMG"], Z1)
    blk = L()
    jz(a, Q["BLOCK"], blk)
    tab(a, T, A["HIGH"], Z0); a.an(T, 0xFF); a.jmp(nohit, cc="NZ")
    a.label(blk)
    pos = L()
    a.movrr(T, Q["X"]); a.subrr(T, P["X"]); a.jmp(pos, cc="C", neg=True)
    a.movrr(T, P["X"]); a.subrr(T, Q["X"])
    a.label(pos)
    a.movrr0(Z1, T); a.movrr0(Z0, V); a.movrr(T, Z0); a.subrr(T, Z1); a.jmp(nohit, cc="C")   # reach - d < 0
    jz(a, Q["HP"], nohit)
    zero, hd = L(), L()
    a.movrr0(Z1, W_); a.movrr(T, Q["HP"]); a.subrr(T, Z1)
    a.jmp(zero, cc="C"); a.jmp(zero, cc="NZ", neg=True)
    a.movrr0(Q["HP"], T); a.jmp(hd)
    a.label(zero); a.ld0(Q["HP"], 0)
    a.label(hd)
    a.ld0(Q["STUN"], 3); a.ld0(Q["MOVE"], 0)
    ps, pl = POP[not is_count]
    a.movrr0(Z1, W_); tab(a, ps, A["S_DMG"], Z1); a.ld(pl, N.POPLIFE)
    kb, edge = L(), L()
    if is_count:
        jcmp(a, Q["X"], "ge", 117, edge); a.ad(Q["X"], 3); a.jmp(kb)
        a.label(edge); a.ld0(Q["X"], 120)
    else:
        jcmp(a, Q["X"], "le", 11, edge); a.ad(Q["X"], 0xFD); a.jmp(kb)
        a.label(edge); a.ld0(Q["X"], 8)
    a.label(kb)
    a.label(nohit)
    a.ad(P["T"], 1)
    tab(a, U, A["DUR"], Z0); a.movrr0(Z1, U)
    a.movrr(T, P["T"]); a.subrr(T, Z1); a.jmp(ret, cc="C")
    a.ld0(P["MOVE"], 0); a.rtn()
    a.label(nomove)
    jz(a, P["BLOCK"], noblk)
    a.ad(P["BLOCK"], 0xFF); a.ld0(P["POSE"], N.BLOCK); a.rtn()
    a.label(noblk)
    jz(a, P["WALK"], nowalk)
    a.ld0(P["WALK"], 0); a.ld0(P["POSE"], N.W2)
    jnbit(a, P["X"], 0x04, ret); a.ld0(P["POSE"], N.W1); a.rtn()
    a.label(nowalk)
    a.ld0(P["POSE"], N.ST)
    a.label(ret); a.rtn()


def emit_control(a):
    a.label("control")
    C, F = CF, FF
    out, n1, n2, n3, n4, nl = L(), L(), L(), L(), L(), L()
    busy_jump(a, C, out)
    jnbit(a, KA, N.K_SH, n1); a.ld0(C["BLOCK"], 1); a.rtn()
    a.label(n1)
    for bit, m, nx in ((N.K_EXE, 1, n2), (N.K_U, 2, n3), (N.K_D, 3, n4)):
        jnbit(a, KA, bit, nx); a.ld0(C["MOVE"], m); a.ld0(C["T"], 0); a.rtn()
        a.label(nx)
    jnbit(a, KA, N.K_L, nl); jcmp(a, C["X"], "lt", 10, nl)
    a.ad(C["X"], 0xFE); a.ld0(C["WALK"], 1); a.rtn()
    a.label(nl)
    jnbit(a, KA, N.K_R, out); jcmp(a, C["X"], "ge", 50, out)
    a.movrr(T, F["X"]); a.subrr(T, C["X"]); a.sb(T, N.GAP + 2); a.jmp(out, cc="C")
    a.ad(C["X"], 2); a.ld0(C["WALK"], 1)
    a.label(out); a.rtn()


def emit_ai(a, A):
    a.label("ai")
    C, F = CF, FF
    out, noblk, near, back = L(), L(), L(), L()
    a.cal("rng"); a.movrr0(0x0F, T)                      # r in $0F
    jz(a, C["MOVE"], noblk)
    a.movrr(T, C["MOVE"]); a.sb(T, 1); a.movrr0(Z0, T)
    tab(a, U, A["SU"], Z0); a.movrr0(Z1, U); a.movrr(T, C["T"]); a.subrr(T, Z1); a.jmp(noblk, cc="C", neg=True)
    tab(a, T, A["HIGH"], Z0); a.an(T, 0xFF); a.jmp(noblk, cc="NZ", neg=True)
    a.movrr(T, F["X"]); a.subrr(T, C["X"]); a.sb(T, 30); a.jmp(noblk, cc="C", neg=True)
    tab(a, U, A["BLOCKP"], ROUND); a.movrr0(Z1, U); a.movrr(T, 0x0F); a.subrr(T, Z1); a.jmp(noblk, cc="C", neg=True)
    busy_jump(a, F, out)
    a.ld0(F["BLOCK"], 4); a.rtn()
    a.label(noblk)
    busy_jump(a, F, out)
    tab(a, U, A["SPEED"], ROUND); a.movrr0(0x0E, U)     # speed in $0E
    a.movrr(T, F["X"]); a.subrr(T, C["X"]); a.sb(T, 23); a.jmp(near, cc="C")
    a.movrr(T, F["X"]); a.subrr(T, C["X"]); a.subrr(T, 0x0E); a.sb(T, N.GAP); a.jmp(out, cc="C")
    a.movrr(T, F["X"]); a.subrr(T, 0x0E); a.movrr0(F["X"], T); a.ld0(F["WALK"], 1); a.rtn()
    a.label(near)
    a.cal("rng"); a.movrr0(0x0F, T)
    tab(a, U, A["ATTACK"], ROUND); a.movrr0(Z1, U); a.movrr(T, 0x0F); a.subrr(T, Z1); a.jmp(back, cc="C", neg=True)
    a.cal("rng"); a.an(T, 7); a.movrr0(Z0, T)
    tab(a, T, A["R8"], ROUND); a.addrr(T, Z0); a.movrr0(Z0, T)
    tab(a, U, A["MOVES"], Z0); a.movrr0(F["MOVE"], U); a.ld0(F["T"], 0); a.rtn()
    a.label(back)
    a.movrr(T, 0x0F); a.sb(T, 243); a.jmp(out, cc="C")
    a.movrr(T, F["X"]); a.addrr(T, 0x0E); a.sb(T, 121); a.jmp(out, cc="C", neg=True)
    a.movrr(T, F["X"]); a.addrr(T, 0x0E); a.movrr0(F["X"], T); a.ld0(F["WALK"], 1)
    a.label(out); a.rtn()


def emit_soundbite(a, A):
    a.label("maybe_sb")
    C, F = CF, FF
    out, due, nodue, mk, mkd, inc = L(), L(), L(), L(), L(), L()
    jcmp(a, MI, "ge", 3, nodue)
    tab(a, U, A["MARKS"], MI); a.movrr0(Z1, U); a.movrr(T, F["HP"]); a.subrr(T, Z1)
    a.jmp(due, cc="C"); a.jmp(due, cc="NZ", neg=True)
    a.label(nodue)
    jcmp(a, QUIET, "le", 150, out)
    a.label(due)
    jz(a, F["HP"], out); jz(a, C["HP"], out)
    jnz(a, C["MOVE"], out); jnz(a, C["STUN"], out); jnz(a, F["MOVE"], out); jnz(a, F["STUN"], out)
    a.label(mk)
    jcmp(a, MI, "ge", 3, mkd)
    tab(a, U, A["MARKS"], MI); a.movrr0(Z1, U); a.movrr(T, F["HP"]); a.subrr(T, Z1)
    a.jmp(inc, cc="C"); a.jmp(inc, cc="NZ", neg=True); a.jmp(mkd)
    a.label(inc); a.ad(MI, 1); a.jmp(mk)
    a.label(mkd)
    a.movrr(T, BSTART); a.addrr(T, NB); a.an(T, 3); a.movrr0(KIND, T)
    a.ad(NB, 1); a.ld0(QUIET, 0)
    a.cal("rng"); a.cal("mod3"); mv00(a, 0x0D, Z1)       # drop
    a.ld0(0x0A, 0); a.ld0(0x09, 0); a.ld0(0x08, 0)       # i, k, placed
    lp, nxt, skip, st1 = L(), L(), L(), L()
    a.label(lp)
    a.movrr(T, 0x09); a.subrr(T, KIND); a.jmp(nxt, cc="NZ", neg=True)
    a.movrr(T, 0x0A); a.subrr(T, 0x0D); a.jmp(skip, cc="NZ", neg=True)
    jnz(a, 0x08, st1)
    mv00(a, 0x0B, 0x09); a.ld0(0x08, 1); a.jmp(skip)
    a.label(st1); mv00(a, 0x0C, 0x09)
    a.label(skip); a.ad(0x0A, 1)
    a.label(nxt); a.ad(0x09, 1); jcmp(a, 0x09, "lt", 4, lp)

    def id3(dst0, k0):                                   # dst = k*3 + mod3(rng)
        a.cal("rng"); a.cal("mod3")
        a.movrr(T, k0); a.addrr(T, k0); a.addrr(T, k0); a.addrr(T, Z1); a.movrr0(dst0, T)
    id3(0x06, KIND); id3(0x0B, 0x0B); id3(0x0C, 0x0C)
    a.cal("rng"); a.cal("mod3"); mv00(a, RIGHT, Z1)
    p1, p2, pd = L(), L(), L()
    jcmp(a, RIGHT, "eq", 1, p1); jcmp(a, RIGHT, "eq", 2, p2)
    mv00(a, OPT0, 0x06); mv00(a, OPT1, 0x0B); mv00(a, OPT2, 0x0C); a.jmp(pd)
    a.label(p1); mv00(a, OPT0, 0x0B); mv00(a, OPT1, 0x06); mv00(a, OPT2, 0x0C); a.jmp(pd)
    a.label(p2); mv00(a, OPT0, 0x0B); mv00(a, OPT1, 0x0C); mv00(a, OPT2, 0x06)
    a.label(pd)
    a.ld0(CHOSEN, 255); a.ld0(SK, 0); a.ld0(MODE, N.T_SB)
    a.ld0(F["POSE"], N.SPIN); a.ld0(C["POSE"], N.ST)
    a.label(out); a.rtn()


def emit_start_fight(a):
    a.label("start_fight")
    a.ld0(MODE, N.T_FIGHT); a.ld0(TT, 0)
    a.ld0(CF["HP"], 100); a.ld0(FF["HP"], 100); a.ld0(FF["X"], 120)
    for P in (CF, FF):
        for k in ("MOVE", "STUN", "BLOCK"): a.ld0(P[k], 0)
        a.ld0(P["POSE"], N.ST)
    a.ld0(MI, 0); a.ld0(QUIET, 0); a.ld0(NB, 0)
    a.ld(0x61, 0); a.ld(0x63, 0)
    a.cal("rng"); a.an(T, 3); a.movrr0(BSTART, T)
    a.rtn()


def emit_tick(a, ids):
    a.label("tick")
    C, F = CF, FF
    a.ad(TT, 1)
    for r in (0x61, 0x63):
        z = L(); a.an(r, 0xFF); a.jmp(z, cc="NZ", neg=True); a.sb(r, 1); a.label(z)
    m1, m2, m3, m4, m5, out, ko = L(), L(), L(), L(), L(), L(), L()
    jcmp(a, MODE, "ne", N.T_TITLE, m1)
    a.ad(TTI, 1)
    jnbit(a, KA, N.K_EXE, out)
    a.ld(RNGH, 0xAC); a.ld(RNGL, 0xE1); a.xorrr(RNGL, TTI)
    a.ld0(ROUND, 0); a.ld0(SCROLL, 0); a.ld0(C["X"], 16); a.cal("start_fight")
    a.label(out); a.rtn()
    a.label(m1)
    jcmp(a, MODE, "ne", N.T_FIGHT, m2)
    a.cal("control"); a.cal("ai"); a.cal("act_c"); a.cal("act_f")
    q = L(); jcmp(a, QUIET, "eq", 255, q); a.ad(QUIET, 1); a.label(q)
    a.cal("maybe_sb")
    jcmp(a, MODE, "ne", N.T_FIGHT, out)
    jz(a, F["HP"], ko); jz(a, C["HP"], ko); a.rtn()
    a.label(ko); a.ld0(MODE, N.T_KO); a.ld0(END, 0); a.rtn()
    a.label(m2)
    jcmp(a, MODE, "ne", N.T_SB, m3)
    a.ad(SK, 1)
    nopick, wrong, res = L(), L(), L()
    jcmp(a, SK, "lt", N.SHOW, nopick); jcmp(a, SK, "ge", N.SHOW + N.PICK, nopick); jcmp(a, CHOSEN, "ne", 255, nopick)
    for i, bit in enumerate((1, 2, 4)):
        nx = L(); jnbit(a, KB, bit, nx); a.ld0(CHOSEN, i); a.jmp(nopick); a.label(nx)
    a.label(nopick)
    jcmp(a, SK, "ne", N.SHOW + N.PICK + N.SAY, out)
    a.movrr(T, CHOSEN); a.subrr(T, RIGHT); a.jmp(wrong, cc="NZ")
    z1 = L(); jcmp(a, F["HP"], "le", 30, z1); a.ad(F["HP"], 256 - 30); a.ld0(F["STUN"], 6); a.jmp(z1 + "p")
    a.label(z1); a.ld0(F["HP"], 0); a.ld0(F["STUN"], 6)
    a.label(z1 + "p"); a.ld(0x62, ids["DMG"][30]); a.ld(0x63, N.POPLIFE); a.jmp(res)
    a.label(wrong)
    z2 = L(); jcmp(a, C["HP"], "le", 15, z2); a.ad(C["HP"], 256 - 15); a.ld0(C["STUN"], 4); a.jmp(z2 + "p")
    a.label(z2); a.ld0(C["HP"], 0); a.ld0(C["STUN"], 4)
    a.label(z2 + "p"); a.ld(0x60, ids["DMG"][15]); a.ld(0x61, N.POPLIFE)
    a.label(res)
    a.ld0(MODE, N.T_FIGHT)
    jz(a, F["HP"], ko); jz(a, C["HP"], ko); a.rtn()
    a.label(m3)
    jcmp(a, MODE, "ne", N.T_KO, m4)
    a.ad(END, 1)
    a.cal("act_c"); a.cal("act_f")
    s12 = L(); jz(a, C["HP"], s12); jcmp(a, END, "le", 12, s12); a.ld0(C["POSE"], N.ST); a.label(s12)
    jcmp(a, END, "le", 30, out)
    alive, notlast, sm, dn = L(), L(), L(), L()
    jnz(a, C["HP"], alive)
    a.ld0(C["HP"], 100); a.ld0(F["HP"], 100)
    jcmp(a, C["X"], "le", 18, sm); a.ad(C["X"], 256 - 10); a.jmp(dn)
    a.label(sm); a.ld0(C["X"], 8); a.label(dn)
    a.ld0(MI, 0); a.ld0(MODE, N.T_FIGHT)
    for P in (C, F):
        for k in ("STUN", "MOVE", "BLOCK"): a.ld0(P[k], 0)
    a.rtn()
    a.label(alive)
    jcmp(a, ROUND, "ne", 3, notlast); a.ld0(MODE, N.T_END); a.ld0(END, 0); a.rtn()
    a.label(notlast); a.ld0(MODE, N.T_WALK); a.ld0(END, 0); a.rtn()
    a.label(m4)
    jcmp(a, MODE, "ne", N.T_WALK, m5)
    a.ad(END, 1)
    wr, wd, w = L(), L(), L()
    jcmp(a, SCROLL, "ge", 46, wr); a.ad(SCROLL, 2); a.jmp(wd)
    a.label(wr); a.ad(SCROLL, 256 - 46)
    a.label(wd)
    a.ld0(C["POSE"], N.W2); jnbit(a, END, 0x02, w); a.ld0(C["POSE"], N.W1); a.label(w)
    jcmp(a, END, "ne", 24, out)
    a.ad(ROUND, 1); a.cal("start_fight"); a.rtn()
    a.label(m5)
    sat = L(); jcmp(a, END, "eq", 255, sat); a.ad(END, 1); a.label(sat)
    mv00(a, Z1, END)
    lp, dn2, sp = L(), L(), L()
    a.label(lp); a.movrr(T, Z1); a.sb(T, 10); a.jmp(dn2, cc="C"); a.movrr0(Z1, T); a.jmp(lp)
    a.label(dn2)
    a.ld0(C["POSE"], N.ST); jcmp(a, Z1, "ge", 5, sp); a.ld0(C["POSE"], N.SPIN); a.label(sp)
    jcmp(a, END, "lt", N.PAGE * (len(N.ENDING) - 1) + 10, out)
    jnbit(a, KA, N.K_EXE, out); a.ld0(MODE, N.T_TITLE); a.rtn()


# ---------------------------------------------------------------- drawing
def fb_at(b, col): return FB + STRIDE * b + XOFF + col


def str_call(a, sid, line, x, white):
    a.ld0(TSTR, sid); a.ld0(TLINE, line); a.ld0(TX, x); a.cal("text_w" if white else "text_b")


def str_call_tab(a, base, idx0, line, x, white):
    tab(a, T, base, idx0); a.movrr0(TSTR, T); a.ld0(TLINE, line); a.ld0(TX, x)
    a.cal("text_w" if white else "text_b")


def emit_render(a, A, ids):
    a.label("render")
    C, F = CF, FF
    nt = L()
    jcmp(a, MODE, "ne", N.T_TITLE, nt)
    a.rtn()
    a.label(nt)
    a.cal("street")
    a.ld(0x51, 0); mvb(a, 0x52, C["POSE"]); mvb(a, 0x50, C["X"]); a.cal("blit")
    nf = L()
    jcmp(a, MODE, "eq", N.T_WALK, nf); jcmp(a, MODE, "eq", N.T_END, nf); jcmp(a, F["X"], "gt", 98, nf)
    a.movrr(0x51, ROUND); a.ld0(Z0, 1); a.addrr(0x51, Z0)
    mvb(a, 0x52, F["POSE"]); mvb(a, 0x50, F["X"]); a.cal("blit")
    a.label(nf)
    for P, (ps, pl) in ((C, POP[True]), (F, POP[False])):       # damage numbers, rising from line 2 to 1
        np_, l1 = L(), L()
        a.an(pl, 0xFF); a.jmp(np_, cc="NZ", neg=True)
        a.movrr0(TSTR, ps); a.movrr(T, P["X"]); a.sb(T, 4); a.movrr0(TX, T)
        a.ld0(TLINE, 1); a.movrr0(Z0, pl); a.movrr(T, Z0); a.sb(T, 5); a.jmp(l1, cc="C"); a.ld0(TLINE, 2)
        a.label(l1); a.cal("text_b")
        a.label(np_)
    o1, o2, o3, hudl, none = L(), L(), L(), L(), L()
    jcmp(a, MODE, "ne", N.T_SB, o1)
    a.cal("strip")
    sh, pk = L(), L()
    jcmp(a, SK, "ge", N.SHOW, sh)
    tab(a, T, A["R4"], ROUND); a.addrr(T, KIND); a.movrr0(0x0E, T)
    str_call_tab(a, A["S_HEAD"], 0x0E, 0, 1, True)
    a.movrr(T, 0x0E); a.addrr(T, 0x0E); a.movrr0(0x0E, T)
    str_call_tab(a, A["S_BITE"], 0x0E, 1, 1, True)
    a.ad(0x0E, 1)
    str_call_tab(a, A["S_BITE"], 0x0E, 2, 1, True)
    a.rtn()
    a.label(sh)
    jcmp(a, SK, "ge", N.SHOW + N.PICK, pk)
    for i, opt in enumerate((OPT0, OPT1, OPT2)):
        hl, dn = L(), L()
        jcmp(a, CHOSEN, "eq", i, hl)
        str_call(a, ids[f"N{i + 1}"], i, 1, True); str_call_tab(a, A["S_REPLY"], opt, i, 9, True); a.jmp(dn)
        a.label(hl)
        a.ld0(Z1, i); a.cal("hilite")
        str_call(a, ids[f"N{i + 1}"], i, 1, False); str_call_tab(a, A["S_REPLY"], opt, i, 9, False)
        a.label(dn)
    a.jmp("timer")
    a.label(pk)
    str_call(a, ids["CB"], 0, 1, True)
    nc, dn, c1, c2, cd, ok = L(), L(), L(), L(), L(), L()
    jcmp(a, CHOSEN, "eq", 255, nc)
    jcmp(a, CHOSEN, "eq", 1, c1); jcmp(a, CHOSEN, "eq", 2, c2); mv00(a, 0x0E, OPT0); a.jmp(cd)
    a.label(c1); mv00(a, 0x0E, OPT1); a.jmp(cd)
    a.label(c2); mv00(a, 0x0E, OPT2)
    a.label(cd)
    str_call_tab(a, A["S_REPLY"], 0x0E, 1, 1, True); a.jmp(dn)
    a.label(nc); str_call(a, ids["DOTS"], 1, 1, True)
    a.label(dn)
    a.movrr(T, CHOSEN); a.subrr(T, RIGHT); a.jmp(ok, cc="NZ", neg=True)
    str_call(a, ids["OOF"], 2, 1, True); a.rtn()
    a.label(ok); str_call(a, ids["NAILED"], 2, 1, True); a.rtn()
    a.label(o1)
    jcmp(a, MODE, "ne", N.T_KO, o2)
    jcmp(a, END, "le", 6, hudl)
    a.cal("strip")
    won = L()
    jz(a, F["HP"], won); str_call(a, ids["BINNED"], 1, 1, True); a.rtn()
    a.label(won); str_call(a, ids["BINTHERE"], 1, 1, True); a.rtn()
    a.label(o2)
    jcmp(a, MODE, "ne", N.T_END, o3)
    a.cal("strip")
    mv00(a, Z1, END); a.ld0(0x0E, 0)                     # page = min(end // PAGE, last), then 3 lines from S_END
    lp, dn = L(), L()
    a.label(lp)
    jcmp(a, 0x0E, "eq", len(N.ENDING) - 1, dn)
    a.movrr(T, Z1); a.sb(T, N.PAGE); a.jmp(dn, cc="C"); a.movrr0(Z1, T); a.ad(0x0E, 1); a.jmp(lp)
    a.label(dn)
    tab(a, T, A["R3"], 0x0E); a.movrr0(0x0E, T)
    for j in range(3):
        str_call_tab(a, A["S_END"], 0x0E, j, 1, True)
        if j < 2: a.ad(0x0E, 1)
    a.rtn()
    a.label(o3)
    jcmp(a, MODE, "eq", N.T_WALK, none)
    jcmp(a, TT, "ge", 8, hudl)
    a.cal("strip"); str_call_tab(a, A["S_ROUNDB"], ROUND, 1, 1, True); a.rtn()
    a.label(hudl)
    a.jmp("hud")
    a.label(none); a.rtn()


def mvb(a, d1, s0):
    a.movrr(d1, s0)


def emit_blit(a, A):
    """blit: sprite cast $51, pose $52 at screen column $50 (bank 1)."""
    a.label("blit")
    a.movrr0(Z1, 0x51); a.movrr(T, Z1); a.addrr(T, Z1); a.movrr0(Z1, T)      # 2c
    a.movrr(T, Z1); a.addrr(T, Z1); a.addrr(T, Z1); a.addrr(T, Z1); a.addrr(T, Z1)    # 10c
    a.movrr0(Z0, 0x52); a.addrr(T, Z0); a.movrr0(Z1, T)
    tab(a, 0x5C, A["SPL"], Z1); tab(a, 0x5D, A["SPH"], Z1)
    set_i(a, 0, 0x5C, 0x5D)
    a.ldm(0x40, 0x43, ireg=0)                            # dx, groups, b0, nb
    a.ld(0x5A, (FB + XOFF) & 0xFF); a.ld(0x5B, (FB + XOFF) >> 8)
    lp, dn = L(), L()
    a.label(lp)
    a.an(0x42, 0xFF); a.jmp(dn, cc="NZ", neg=True)
    add16(a, 0x5A, STRIDE); a.sb(0x42, 1); a.jmp(lp)
    a.label(dn)
    # + x + dx, dx sign-extended
    a.movrr0(0x0A, 0x50); a.ld0(0x0B, 0); a.addm(0x5A, 0x0A, 2)
    pos = L()
    a.movrr0(0x0A, 0x40); a.ld0(0x0B, 0)
    a.movrr(T, 0x0A); a.an(T, 0x80); a.jmp(pos, cc="NZ", neg=True); a.ld0(0x0B, 0xFF)
    a.label(pos)
    a.addm(0x5A, 0x0A, 2)
    bl, gl = L(), L()
    a.label(bl)
    set_i(a, 1, 0x5A, 0x5B)
    cp16(a, 0x52, 0x5A); add16(a, 0x52, 0xFFFF); set_i(a, 2, 0x52, 0x53)
    a.movrr0(Z0, 0x41); a.movrr(0x58, Z0)                # groups left
    a.label(gl)
    a.ldm(0x48, 0x4B, ireg=1)
    a.ldm(0x00, 0x03, ireg=0, bank1=False); a.ldm(0x08, 0x0B, ireg=0, bank1=False)
    a.andm(0x48, 0x00, 4)
    a.orm(0x48, 0x08, 4)
    a.stm(0x48, 0x4B, ireg=2)
    a.sb(0x58, 1); a.jmp(gl, cc="NZ")
    add16(a, 0x5A, STRIDE)
    a.sb(0x43, 1); a.jmp(bl, cc="NZ")
    a.rtn()


def emit_text(a, A):
    """text_b / text_w: string TSTR on line TLINE from column TX, ink black (OR) or white (clear)."""
    for white in (False, True):
        a.label("text_w" if white else "text_b")
        tab(a, 0x44, A["STRL"], TSTR); tab(a, 0x45, A["STRH"], TSTR)
        ld, l1 = L(), L()
        a.ld(0x5A, fb_at(0, 0) & 0xFF); a.ld(0x5B, fb_at(0, 0) >> 8); a.ld0(0x0C, 0); a.ld0(0x0D, 0)
        jcmp(a, TLINE, "ne", 2, l1)
        a.ld(0x5A, fb_at(1, 0) & 0xFF); a.ld(0x5B, fb_at(1, 0) >> 8); a.ld0(0x0C, 12)
        a.label(l1)
        jcmp(a, TLINE, "ne", 1, ld); a.ld0(0x0C, 6)
        a.label(ld)
        mv00(a, 0x0A, TX); a.ld0(0x0B, 0); a.addm(0x5A, 0x0A, 2)
        lp, dn = L(), L()
        a.label(lp)
        set_i(a, 0, 0x44, 0x45)
        a.ldm(0x50, 0x50, ireg=0)
        a.movrr(0x44, 0x38); a.movrr0(Z0, 0x78); a.movrr(0x45, Z0)
        a.an(0x50, 0xFF); a.jmp(dn, cc="NZ", neg=True)
        a.sb(0x50, 32); a.movrr0(Z1, 0x50)
        tab(a, 0x5C, A["GLL"], Z1); tab(a, 0x5D, A["GLH"], Z1)
        a.addm(0x5C, 0x0C, 2)
        set_i(a, 0, 0x5C, 0x5D)
        a.ldm(0x00, 0x05, ireg=0, bank1=False)
        for half, src in ((0, 0x00), (1, 0x03)):
            fb = 0x48 + src
            if half: add16(a, 0x5A, STRIDE)
            set_i(a, 1, 0x5A, 0x5B)
            a.ldm(fb, fb + 2, ireg=1)
            a.orm(fb, src, 3)
            if white: a.xrm(fb, src, 3)
            cp16(a, 0x52, 0x5A); add16(a, 0x52, 0xFFFF); set_i(a, 2, 0x52, 0x53)
            a.stm(fb, fb + 2, ireg=2)
        add16(a, 0x5A, 4 - STRIDE)
        a.jmp(lp)
        a.label(dn); a.rtn()


def row_op(a, b, mask, op, ncols=96):
    """Band b, columns 0..ncols-1: OR mask in, or AND it (through the rowop_or / rowop_and loops)."""
    for r in range(8): a.ld0(0x08 + r, mask)
    a.ldw(0, fb_at(b, 0)); a.ldw(2, fb_at(b, 0) - 1)
    full, rem = divmod(ncols, 8)
    a.ld(0x58, full); a.cal("rowop_" + op)
    if rem:
        f = a.orm if op == "or" else a.andm
        a.ldm(0x48, 0x48 + rem - 1, ireg=0); f(0x48, 0x08, rem); a.stm(0x48, 0x48 + rem - 1, ireg=2)


def emit_rowops(a):
    for op in ("or", "and"):
        a.label("rowop_" + op); lp = L(); a.label(lp)
        a.ldm(0x48, 0x4F, ireg=0); (a.orm if op == "or" else a.andm)(0x48, 0x08, 8); a.stm(0x48, 0x4F, ireg=2)
        a.sb(0x58, 1); a.jmp(lp, cc="NZ"); a.rtn()
    a.label("copy12"); lp = L(); a.ld(0x58, 12); a.label(lp)
    a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.sb(0x58, 1); a.jmp(lp, cc="NZ"); a.rtn()


def emit_fills(a, A):
    a.label("street")
    for b in range(8):
        base = A["BG"] + 144 * b
        a.ld(0x5A, base & 0xFF); a.ld(0x5B, base >> 8)
        mv00(a, 0x0A, SCROLL); a.ld0(0x0B, 0); a.addm(0x5A, 0x0A, 2)
        set_i(a, 0, 0x5A, 0x5B)
        a.ldw(2, fb_at(b, 0) - 1); a.cal("copy12")
    a.rtn()
    a.label("strip")
    for b in range(3): row_op(a, b, N.rows_mask(0, 17, b), "or")
    a.rtn()
    a.label("hilite")
    for i, (y0, y1) in enumerate(N.LINE_ROWS):
        nx = L()
        jcmp(a, Z1, "ne", i, nx)
        for b in range(3):
            m = N.rows_mask(y0, y1, b)
            if m: row_op(a, b, ~m & 0xFF, "and", N.W - 3)
        a.rtn()
        a.label(nx)
    a.rtn()
    a.label("timer")
    a.movrr(T, SK); a.sb(T, N.SHOW); a.movrr0(Z1, T); a.addrr(T, Z1); a.addrr(T, Z1); a.movrr0(Z1, T)
    tab(a, 0x40, A["TIMER"], Z1); a.ad(Z1, 1); tab(a, 0x41, A["TIMER"], Z1); a.ad(Z1, 1); tab(a, 0x42, A["TIMER"], Z1)
    clear2 = N.rows_mask(0, 17, 2)
    for x in (N.W - 2, N.W - 1):
        a.ldw(2, fb_at(0, x) - 1); a.st_inc(0x40, 2)
        a.ldw(2, fb_at(1, x) - 1); a.st_inc(0x41, 2)
        a.ldw(0, fb_at(2, x)); a.ldm(U, U, ireg=0); a.an(U, ~clear2 & 0xFF)
        a.movrr0(Z0, 0x42); orrr(a, U, Z0)
        a.ldw(2, fb_at(2, x) - 1); a.st_inc(U, 2)
    a.rtn()


def emit_hud(a, A, ids):
    a.label("hud")
    C, F = CF, FF
    row_op(a, 0, ~N.rows_mask(0, 6, 0) & 0xFF, "and")
    str_call(a, ids["COUNT"], 0, 1, False)
    tab(a, T, A["TAGX"], ROUND); a.movrr0(TX, T)
    tab(a, T, A["S_TAG"], ROUND); a.movrr0(TSTR, T); a.ld0(TLINE, 0); a.cal("text_b")
    r13, r2 = N.BIT[1] | N.BIT[3], N.BIT[2]
    for P, x0, rev in ((C, 22, False), (F, 53, True)):
        a.movrr(T, P["HP"]); a.movrr0(Z1, T); a.ld0(0x0C, 0)
        lp, dn = L(), L()
        a.label(lp); a.movrr(T, Z1); a.sb(T, 5); a.jmp(dn, cc="C"); a.movrr0(Z1, T); a.ad(0x0C, 1); a.jmp(lp)
        a.label(dn)
        if rev:
            a.ld(T, 20); a.subrr(T, 0x0C); a.movrr0(0x0C, T)
        a.ldw(0, fb_at(0, x0)); a.ldw(2, fb_at(0, x0) - 1); a.ld0(0x0D, 0)
        lp2, nofill = L(), L()
        a.label(lp2)
        a.ldm(U, U, ireg=0); or1(a, U, r13)
        a.movrr(T, 0x0D); a.subrr(T, 0x0C)
        a.jmp(nofill, cc="C") if rev else a.jmp(nofill, cc="C", neg=True)
        or1(a, U, r2)
        a.label(nofill)
        a.st_inc(U, 2)
        a.ad(0x0D, 1); jcmp(a, 0x0D, "lt", 20, lp2)
    a.rtn()


def emit_lcd(a, A):
    """lcd: send the frame, or on the title page the title image, to the LCD."""
    a.label("send12"); lp = L(); a.ld(0x58, 12); a.label(lp)
    a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT); a.sb(0x58, 1); a.jmp(lp, cc="NZ"); a.rtn()
    a.label("lcd")
    tl = L()
    jcmp(a, MODE, "eq", N.T_TITLE, tl)
    for bank in (0, 1):
        D.gfx_cmd(a, bank)
        for band in range(4):
            a.ldw(0, fb_at(4 * bank + band, 0)); a.cal("send12")
    a.rtn()
    a.label(tl)
    for bank in (0, 1):
        D.gfx_cmd(a, bank)
        a.ldw(0, A["TITLE"] + 384 * bank)
        lp = L(); a.ld(0x58, 48); a.label(lp)
        a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT); a.sb(0x58, 1); a.jmp(lp, cc="NZ")
    a.rtn()


# ---------------------------------------------------------------- checks
def run(nticks, keys):
    a, dst, cs, left = build(keys=keys, stop_after=nticks, name="rom-binface-test")
    shot = os.path.join(ROOT, "out", "binface.pgm")
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}", BENCH_RAM2K="1")
    sc = os.path.join(ROOT, "out", "binface.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait {300 + nticks * 200}\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr
    cyc = [int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")]
    return D.read_pgm(shot), cyc, cs, left, out


def record_gif(path=os.path.join(HERE, "binface-native.gif"), ms=100, secs=75):
    """Play the real ROM with the keyboard at the calculator's real speed, and save it as a GIF."""
    from PIL import Image
    a, dst, cs, left = build()
    rec = os.path.join(ROOT, "out", "binface-frames"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    body = "wait 1500\nhold 150\npress EXE\nwait 1200\nhold 1500\npress RIGHT\n"
    beat = ["EXE", "EXE", "UP", "DOWN", "SHIFT", "EXE", "DOWN", "1", "2", "3", "UP", "EXE", "RIGHT"]
    t = 0
    while t < secs * 1000:
        for k in beat:
            body += f"wait 350\nhold 150\npress {k}\n"; t += 500
    sc = os.path.join(ROOT, "out", "binface-rec.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait 200\nrecord {rec} {ms}\n{body}record off\n")
    subprocess.run([os.path.join(ROOT, "build", "fxrun"), "-d", dst, sc], check=True, capture_output=True)
    files = sorted(f for f in os.listdir(rec) if f.endswith(".pgm"))
    frames = [Image.open(os.path.join(rec, f)).convert("L").resize((96 * 2, 64 * 2), Image.NEAREST).convert("P")
              for f in files]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0, optimize=True)
    print(f"{len(frames)} frames -> {path} ({os.path.getsize(path) // 1024} KB); code {cs} B, ROM left {left} B")


if __name__ == "__main__":
    if "gif" in sys.argv[1:]: record_gif(); sys.exit()
    N.rom_data()
    frames, keys, g = N.play(2600)
    for n in [int(v) for v in sys.argv[1:]] or [1, 10, 60, 200, 400, 700, 1000, 1300, 1600, 1900, 2050]:
        got, cyc, cs, left, out = run(n, keys[:n + 2])
        want = frames[n - 1]
        diff = sum(bool(got[y][x]) != bool(want[y][x]) for y in range(64) for x in range(96))
        print(f"tick {n}: pixel diffs {diff}; code {cs} B, ROM left {left} B, cycles {cyc[-3:]}")
