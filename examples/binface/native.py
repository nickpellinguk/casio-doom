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
from asm import Asm, CMD, DAT
import extrom as X, drawkernel as D
import nmodel as N, game as G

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
    t["MARKS"] = bytes(N.MARKS + [0]); t["R3"] = bytes([0, 3, 6, 9]); t["R8"] = bytes([0, 8, 16, 24])
    t["R4"] = bytes([0, 4, 8, 12])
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
                 ("EST1", "  THE ESTABLISHMENT"), ("EST2", "    HAS BEEN BINNED."), ("N1", "1"), ("N2", "2"), ("N3", "3")]:
        ids[k] = sid(s)
    for k in ("HEAD", "BITE", "REPLY", "ROUNDB", "TAG"): t["S_" + k] = bytes(ids[k])
    t["TAGX"] = bytes(N.W - 1 - 4 * len(o["tag"]) for o in N.OPP)
    return data, t, strs, ids


# ---------------------------------------------------------------- the build
class Layout:
    """First-fit placement of ROM blobs into the free spans."""
    def __init__(s):
        s.free = [(0x0000, CODE)] + [(CODE, 0x4000)] + X.high_free()
        s.blobs = []

    def code_at(s, n):
        lo, hi = s.free[1]; assert lo == CODE and CODE + n <= hi, n
        s.free[1] = (CODE + n, hi)

    def put(s, b):
        for i, (lo, hi) in enumerate(s.free):
            if hi - lo >= len(b):
                s.free[i] = (lo + len(b), hi); s.blobs.append((lo, b)); return lo
        raise MemoryError(f"no room for {len(b)} bytes; free {[hex(h - l) for l, h in s.free]}")

    def left(s): return sum(h - l for l, h in s.free)


def build(keys=None, stop_after=None, delay=0):
    data, t, strs, ids = rom_tables()
    lay = Layout()
    # a first pass assembles at dummy addresses to learn the code's size; the second places everything
    for pass_ in (0, 1):
        if pass_:
            lay = Layout(); lay.code_at(size)
            addr = {}
            sprite_keys = [(w, p) for w in N.CAST for p in N.POSES]
            spa = [lay.put(data["spr"][k]) for k in sprite_keys]
            addr["SPL"] = lay.put(bytes(x & 0xFF for x in spa)); addr["SPH"] = lay.put(bytes(x >> 8 for x in spa))
            addr["BG"] = lay.put(data["bg"]); addr["TITLE"] = lay.put(data["title"]); addr["FONT"] = lay.put(data["font"])
            gl = [addr["FONT"] + 18 * i for i in range(len(N.GLYPHS))]
            addr["GLL"] = lay.put(bytes(x & 0xFF for x in gl)); addr["GLH"] = lay.put(bytes(x >> 8 for x in gl))
            sa = [lay.put(s.encode() + b"\0") for s in strs]
            addr["STRL"] = lay.put(bytes(x & 0xFF for x in sa)); addr["STRH"] = lay.put(bytes(x >> 8 for x in sa))
            for k, v in t.items(): addr[k] = lay.put(v)
            if keys is not None:
                ks = bytearray()
                for k in keys: ks += bytes([k & 0x3F, (k >> 6) & 7])
                addr["KEYS"] = lay.put(bytes(ks))
        else:
            addr = {k: 0x0100 for k in ["SPL", "SPH", "BG", "TITLE", "FONT", "GLL", "GLH", "STRL", "STRH", "KEYS"] + list(t)}
        a = Asm(CODE)
        emit_all(a, addr, ids, keys is not None, stop_after, delay)
        code = a.assemble()
        size = len(code)
    return a, code, lay, addr


def make_rom(code, lay, name="rom-binface"):
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    X.wipe(rom1)
    X.place(rom1, [(CODE, code)] + lay.blobs)
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst


# ---------------------------------------------------------------- code
def emit_all(a, A, ids, scripted, stop_after, delay):
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    for r in range(0x10, 0x36): a.ld0(r, 0)
    a.ld(RNGL, 0xE1); a.ld(RNGH, 0xAC)
    if scripted:
        a.ld(SPL_, A["KEYS"] & 0xFF); a.ld(SPH_, A["KEYS"] >> 8)
        a.ld(CNTL, stop_after & 0xFF); a.ld(CNTH, stop_after >> 8)
    a.label("loop")
    emit_keys(a, scripted)
    a.label("A")
    a.cal("tick")
    a.cal("render")
    a.cal("lcd")
    a.label("B")
    if delay:
        a.ld(0x50, delay); a.label("dl"); a.ld(0x51, 0xFF); a.label("di")
        a.sb(0x51, 1); a.jmp("di", cc="NZ"); a.sb(0x50, 1); a.jmp("dl", cc="NZ")
    if scripted:
        a.sb(CNTL, 1); a.jmp("go", cc="C", neg=True); a.sb(CNTH, 1); a.jmp("halt", cc="C")
        a.label("go")
        a.movrr(T, CNTL); a.movrr0(Z0, CNTH); a.orrr(T, Z0); a.jmp("loop", cc="NZ")
        a.label("halt"); a.jmp("halt")
    a.jmp("loop")
    emit_rng(a); emit_mod3(a)
    emit_tick(a, A)
    emit_act(a, A, CF, FF, True, "act_c"); emit_act(a, A, FF, CF, False, "act_f")
    emit_control(a, A); emit_ai(a, A); emit_soundbite(a, A)
    emit_render(a, A, ids)
    emit_blit(a, A); emit_text(a, A); emit_fills(a, A); emit_lcd(a, A)


def emit_keys(a, scripted):
    if scripted:
        set_i(a, 0, SPL_, SPH_)
        a.ldm(0x50, 0x51, ireg=0)
        a.movrr0(KA, 0x50); a.movrr0(KB, 0x51)
        a.movrr(SPL_, 0x38); a.movrr0(Z0, 0x78); a.movrr(SPH_, Z0)
        return
    a.pst("KO", 0x44); a.gst_ki(T); a.an(T, 0x78); a.rod(T); a.rod(T); a.rod(T); a.movrr0(KA, T)
    a.pst("KO", 0x42); a.gst_ki(U)
    a.movrr0(Z0, U); a.movrr(T, Z0); a.an(T, 0x08); a.rou(T); a.movrr0(Z1, T)       # EXE -> 16
    a.an(U, 0x01); a.diu(U); a.rou(U)                                                 # SHIFT -> 32
    a.movrr(T, KA); a.movrr0(Z0, U); a.orrr(T, Z0); a.movrr0(Z0, T); a.movrr(T, Z0)
    a.orrr(T, Z1); a.movrr0(KA, T)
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


def busy_jump(a, P, lab):
    """Jump to lab if the fighter is busy (moving, stunned, blocking or down)."""
    jnz(a, P["MOVE"], lab); jnz(a, P["STUN"], lab); jnz(a, P["BLOCK"], lab); jz(a, P["HP"], lab)


def emit_act(a, A, P, Q, is_count, name):
    a.label(name)
    nost, alive, nomove, noblk, nowalk, w2 = L(), L(), L(), L(), L(), L()
    jz(a, P["STUN"], nost)
    a.ad(P["STUN"], 0xFF)
    a.ld0(P["POSE"], N.HIT); jnz(a, P["HP"], L("x") if False else alive + "r")
    a.ld0(P["POSE"], N.DOWN)
    a.label(alive + "r"); a.rtn()
    a.label(nost)
    jnz(a, P["HP"], alive)
    a.ld0(P["POSE"], N.DOWN); a.rtn()
    a.label(alive)
    jz(a, P["MOVE"], nomove)
    # idx = move - 1 (Z0)
    a.movrr(T, P["MOVE"]); a.sb(T, 1); a.movrr0(Z0, T)
    tab(a, U, A["SU"], Z0)                              # U = start-up
    a.movrr0(Z1, U)
    ps = L(); pe = L()
    a.ld0(P["POSE"], N.ST)
    a.movrr(T, P["T"]); a.subrr(T, Z1); a.jmp(pe, cc="C")
    tab(a, T, A["MPOSE"], Z0); a.movrr0(P["POSE"], T)
    a.label(pe)
    nohit = L()
    a.movrr(T, P["T"]); a.subrr(T, Z1); a.jmp(nohit, cc="NZ")
    # the active tick: reach and damage
    if is_count:
        tab(a, V, A["CREACH"], Z0); tab(a, W_, A["CDMG"], Z0)
    else:
        tab(a, T, A["R3"], ROUND); a.movrr0(Z1, T); a.movrr(T, Z1); a.movrr0(Z1, T)
        a.movrr(T, Z1); a.addrr(T, Z0); a.movrr0(Z1, T)       # round*3 + idx
        tab(a, V, A["FREACH"], Z1); tab(a, W_, A["FDMG"], Z1)
    # blocked = Q.block and high
    blk = L()
    jz(a, Q["BLOCK"], blk)
    tab(a, T, A["HIGH"], Z0); a.an(T, 0xFF); a.jmp(nohit, cc="NZ")
    a.label(blk)
    # d = |Q.X - P.X|
    pos = L(); dd = L()
    a.movrr(T, Q["X"]); a.subrr(T, P["X"]); a.jmp(pos, cc="C", neg=True)
    a.movrr(T, P["X"]); a.subrr(T, Q["X"])
    a.label(pos)
    # d <= reach: reach - d >= 0  ->  T = d; V - T
    a.movrr0(Z1, T); a.movrr(T, 0x55 if False else V); a.subrr(T, Z1); a.jmp(nohit, cc="C")
    jz(a, Q["HP"], nohit)
    # Q.hp = hp - dmg if hp > dmg else 0
    zero, hd = L(), L()
    a.movrr0(Z1, W_); a.movrr(T, Q["HP"]); a.subrr(T, Z1); a.jmp(zero, cc="C"); a.jmp(zero, cc="NZ", neg=True)
    a.movrr0(Q["HP"], T); a.jmp(hd)
    a.label(zero); a.ld0(Q["HP"], 0)
    a.label(hd)
    a.ld0(Q["STUN"], 3); a.ld0(Q["MOVE"], 0)
    kb = L()
    if is_count:                                        # foe knocked back right: x + 3 if x < 117 else 120
        big = L()
        jcmp(a, Q["X"], "ge", 117, big); a.ad(Q["X"], 3); a.jmp(kb)
        a.label(big); a.ld0(Q["X"], 120)
    else:                                               # count knocked back left: x - 3 if x > 11 else 8
        small = L()
        jcmp(a, Q["X"], "le", 11, small); a.ad(Q["X"], 0xFD); a.jmp(kb)
        a.label(small); a.ld0(Q["X"], 8)
    a.label(kb)
    a.label(nohit)
    a.ad(P["T"], 1)
    tab(a, U, A["DUR"], Z0); a.movrr0(Z1, U)
    a.movrr(T, P["T"]); a.subrr(T, Z1); a.jmp(L("r") if False else nomove + "r", cc="C")
    a.ld0(P["MOVE"], 0)
    a.label(nomove + "r"); a.rtn()
    a.label(nomove)
    jz(a, P["BLOCK"], noblk)
    a.ad(P["BLOCK"], 0xFF); a.ld0(P["POSE"], N.BLOCK); a.rtn()
    a.label(noblk)
    jz(a, P["WALK"], nowalk)
    a.ld0(P["WALK"], 0); a.ld0(P["POSE"], N.W2)
    jnbit(a, P["X"], 0x04, w2 + "e"); a.ld0(P["POSE"], N.W1)
    a.label(w2 + "e"); a.rtn()
    a.label(nowalk)
    a.ld0(P["POSE"], N.ST); a.rtn()


def emit_control(a, A):
    """The player: block, punch, kicks, or walk."""
    a.label("control")
    C, F = CF, FF
    out = L()
    busy_jump(a, C, out)
    n1, n2, n3, n4, nl, nr = L(), L(), L(), L(), L(), L()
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
    a.cal("rng")                                        # r (Z1)
    a.movrr0(0x0F, T)                                   # keep r in bank-0 $0F
    # winding(c) and high and dist < 30 and r < block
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
    tab(a, U, A["SPEED"], ROUND); a.movrr0(0x0E, U)     # speed in bank-0 $0E
    a.movrr(T, F["X"]); a.subrr(T, C["X"]); a.sb(T, 23); a.jmp(near, cc="C")
    # far: walk in if dist - speed >= GAP
    a.movrr(T, F["X"]); a.subrr(T, C["X"]); a.subrr(T, 0x0E); a.sb(T, N.GAP); a.jmp(out, cc="C")
    a.movrr(T, F["X"]); a.subrr(T, 0x0E); a.movrr0(F["X"], T); a.ld0(F["WALK"], 1); a.rtn()
    a.label(near)
    a.cal("rng"); a.movrr0(0x0F, T)
    tab(a, U, A["ATTACK"], ROUND); a.movrr0(Z1, U); a.movrr(T, 0x0F); a.subrr(T, Z1); a.jmp(back, cc="C", neg=True)
    a.cal("rng"); a.an(T, 7); a.movrr0(Z0, T)
    tab(a, U, A["R8"], ROUND); a.movrr0(Z1, U); a.movrr(T, Z0); a.addrr(T, Z1); a.movrr0(Z0, T)
    tab(a, U, A["MOVES"], Z0); a.movrr0(F["MOVE"], U); a.ld0(F["T"], 0); a.rtn()
    a.label(back)
    a.movrr(T, 0x0F); a.sb(T, 243); a.jmp(out, cc="C")
    a.movrr(T, F["X"]); a.addrr(T, 0x0E); a.sb(T, 121); a.jmp(out, cc="C", neg=True)
    a.movrr(T, F["X"]); a.addrr(T, 0x0E); a.movrr0(F["X"], T); a.ld0(F["WALK"], 1)
    a.label(out); a.rtn()


def emit_soundbite(a, A):
    """maybe_soundbite: start a soundbite battle if one is due."""
    a.label("maybe_sb")
    C, F = CF, FF
    out, due, nodue, mk, mkd = L(), L(), L(), L(), L()
    # due = (mi < 3 and f.hp <= MARKS[mi]) or quiet > 150
    jcmp(a, MI, "ge", 3, nodue)
    tab(a, U, A["MARKS"], MI); a.movrr0(Z1, U); a.movrr(T, F["HP"]); a.subrr(T, Z1)
    a.jmp(due, cc="C"); a.jmp(due, cc="NZ", neg=True)
    a.label(nodue)
    jcmp(a, QUIET, "le", 150, out)
    a.label(due)
    jz(a, F["HP"], out); jz(a, C["HP"], out)
    jnz(a, C["MOVE"], out); jnz(a, C["STUN"], out); jnz(a, F["MOVE"], out); jnz(a, F["STUN"], out)
    a.label(mk)                                          # while mi < 3 and f.hp <= MARKS[mi]: mi += 1
    jcmp(a, MI, "ge", 3, mkd)
    tab(a, U, A["MARKS"], MI); a.movrr0(Z1, U); a.movrr(T, F["HP"]); a.subrr(T, Z1)
    inc = L(); a.jmp(inc, cc="C"); a.jmp(inc, cc="NZ", neg=True); a.jmp(mkd)
    a.label(inc); a.ad(MI, 1); a.jmp(mk)
    a.label(mkd)
    a.movrr(T, BSTART); a.addrr(T, NB); a.an(T, 3); a.movrr0(KIND, T)
    a.ad(NB, 1); a.ld0(QUIET, 0)
    # the wrong kinds: the others in order, less the one at index drop
    a.cal("rng"); a.cal("mod3"); a.movrr0(0x0D, 0x40 + 0) if False else None
    a.movrr(T, Z1); a.movrr0(0x0D, T)                   # drop in $0D
    # w0, w1 (bank-0 $0B, $0C): walk k = 0..3, skipping kind, skipping the drop'th other
    a.ld0(0x0A, 0)                                      # i: index among the others
    a.ld0(0x09, 0)                                      # k
    a.ld0(0x08, 0)                                      # how many wrongs placed
    lp, nxt, skip = L(), L(), L()
    a.label(lp)
    a.movrr(T, 0x09); a.subrr(T, KIND); a.jmp(nxt, cc="NZ", neg=True)
    a.movrr(T, 0x0A); a.subrr(T, 0x0D); a.jmp(skip, cc="NZ", neg=True)
    st1 = L()
    a.movrr(T, 0x08); a.an(T, 0xFF); a.jmp(st1, cc="NZ")
    a.movrr(T, 0x09); a.movrr0(0x0B, T); a.ld0(0x08, 1); a.jmp(skip)
    a.label(st1); a.movrr(T, 0x09); a.movrr0(0x0C, T)
    a.label(skip); a.ad(0x0A, 1)
    a.label(nxt); a.ad(0x09, 1); jcmp(a, 0x09, "lt", 4, lp)
    # right_id = kind*3 + mod3(rng) (Z0 keeps kind*3 in $07)
    def times3(dst0, src0):
        a.movrr(T, src0); a.addrr(T, src0); a.addrr(T, src0); a.movrr0(dst0, T)
    a.cal("rng"); a.cal("mod3"); times3(0x07, KIND); a.movrr(T, 0x07); a.addrr(T, Z1); a.movrr0(0x06, T)   # right id $06
    a.cal("rng"); a.cal("mod3"); times3(0x07, 0x0B); a.movrr(T, 0x07); a.addrr(T, Z1); a.movrr0(0x0B, T)   # wrong id 0
    a.cal("rng"); a.cal("mod3"); times3(0x07, 0x0C); a.movrr(T, 0x07); a.addrr(T, Z1); a.movrr0(0x0C, T)   # wrong id 1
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
    a.cal("rng"); a.an(T, 3); a.movrr0(BSTART, T)
    a.rtn()


def emit_tick(a, A):
    emit_start_fight(a)
    a.label("tick")
    C, F = CF, FF
    a.ad(TT, 1)
    m1, m2, m3, m4, m5 = L(), L(), L(), L(), L()
    jcmp(a, MODE, "ne", N.T_TITLE, m1)
    a.ad(TTI, 1)
    out = L()
    jnbit(a, KA, N.K_EXE, out)
    a.movrr(T, TTI); a.movrr0(Z0, T); a.ld(RNGH, 0xAC); a.ld(RNGL, 0xE1); a.xorrr(RNGL, Z0)
    a.ld0(ROUND, 0); a.ld0(SCROLL, 0); a.ld0(C["X"], 16); a.cal("start_fight")
    a.label(out); a.rtn()
    a.label(m1)
    jcmp(a, MODE, "ne", N.T_FIGHT, m2)
    a.cal("control"); a.cal("ai"); a.cal("act_c"); a.cal("act_f")
    q = L(); jcmp(a, QUIET, "eq", 255, q); a.ad(QUIET, 1); a.label(q)
    a.cal("maybe_sb")
    jcmp(a, MODE, "ne", N.T_FIGHT, out)
    ko = L()
    jz(a, F["HP"], ko); jz(a, C["HP"], ko); a.rtn()
    a.label(ko); a.ld0(MODE, N.T_KO); a.ld0(END, 0); a.rtn()
    a.label(m2)
    jcmp(a, MODE, "ne", N.T_SB, m3)
    a.ad(SK, 1)
    nopick, picked = L(), L()
    jcmp(a, SK, "lt", N.SHOW, nopick); jcmp(a, SK, "ge", N.SHOW + N.PICK, nopick); jcmp(a, CHOSEN, "ne", 255, nopick)
    for i, bit in enumerate((1, 2, 4)):
        nx = L(); jnbit(a, KB, bit, nx); a.ld0(CHOSEN, i); a.jmp(nopick); a.label(nx)
    a.label(nopick)
    jcmp(a, SK, "ne", N.SHOW + N.PICK + N.SAY, out)
    wrong, res = L(), L()
    a.movrr(T, CHOSEN); a.subrr(T, RIGHT); a.jmp(wrong, cc="NZ")
    z1 = L(); jcmp(a, F["HP"], "le", 30, z1); a.ad(F["HP"], 256 - 30); a.ld0(F["STUN"], 6); a.jmp(res)
    a.label(z1); a.ld0(F["HP"], 0); a.ld0(F["STUN"], 6); a.jmp(res)
    a.label(wrong)
    z2 = L(); jcmp(a, C["HP"], "le", 15, z2); a.ad(C["HP"], 256 - 15); a.ld0(C["STUN"], 4); a.jmp(res)
    a.label(z2); a.ld0(C["HP"], 0); a.ld0(C["STUN"], 4)
    a.label(res)
    a.ld0(MODE, N.T_FIGHT)
    jz(a, F["HP"], ko); jz(a, C["HP"], ko); a.rtn()
    a.label(m3)
    jcmp(a, MODE, "ne", N.T_KO, m4)
    a.ad(END, 1)
    a.cal("act_c"); a.cal("act_f")
    s12 = L(); jz(a, C["HP"], s12); jcmp(a, END, "le", 12, s12); a.ld0(C["POSE"], N.ST); a.label(s12)
    jcmp(a, END, "le", 30, out)
    alive, notlast = L(), L()
    jnz(a, C["HP"], alive)
    a.ld0(C["HP"], 100); a.ld0(F["HP"], 100)
    sm = L(); dn = L(); jcmp(a, C["X"], "le", 18, sm); a.ad(C["X"], 256 - 10); a.jmp(dn)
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
    wr, wd = L(), L()
    jcmp(a, SCROLL, "ge", 46, wr); a.ad(SCROLL, 2); a.jmp(wd)
    a.label(wr); a.ad(SCROLL, 256 - 46)
    a.label(wd)
    a.ld0(C["POSE"], N.W2); w = L(); jnbit(a, END, 0x02, w); a.ld0(C["POSE"], N.W1); a.label(w)
    jcmp(a, END, "ne", 24, out)
    a.ad(ROUND, 1); a.cal("start_fight"); a.rtn()
    a.label(m5)                                          # the end
    a.ad(END, 1)
    # pose: spin if end % 10 < 5
    a.movrr(T, END); a.movrr0(Z1, T)
    lp, dn2 = L(), L()
    a.label(lp); a.movrr(T, Z1); a.sb(T, 10); a.jmp(dn2, cc="C"); a.movrr0(Z1, T); a.jmp(lp)
    a.label(dn2)
    a.ld0(C["POSE"], N.ST); sp = L(); jcmp(a, Z1, "ge", 5, sp); a.ld0(C["POSE"], N.SPIN); a.label(sp)
    jcmp(a, END, "ne", 40, out); a.ld0(MODE, N.T_TITLE); a.rtn()


# ---------------------------------------------------------------- drawing
def str_call(a, sid, line, x, white):
    a.ld0(TSTR, sid); a.ld0(TLINE, line); a.ld0(TX, x); a.cal("text_w" if white else "text_b")


def str_call_tab(a, base, idx0, line, x, white):
    """Draw string number ROM[base + idx0]."""
    tab(a, T, base, idx0); a.movrr0(TSTR, T); a.ld0(TLINE, line); a.ld0(TX, x)
    a.cal("text_w" if white else "text_b")


def emit_render(a, A, ids):
    a.label("render")
    C, F = CF, FF
    nt = L()
    jcmp(a, MODE, "ne", N.T_TITLE, nt)
    a.ld0(Z0, 1); a.rtn()                                # title: lcd streams the title image
    a.label(nt)
    a.ld0(Z0, 0)
    a.cal("street")
    # the Count
    a.ld0(0x06, 0); a.movrr(T, C["POSE"]); a.movrr0(0x07, T); a.movrr(T, C["X"]); a.movrr0(0x05, T); a.cal("blit")
    # the foe, unless walking on / the end, or off to the right
    nf = L()
    jcmp(a, MODE, "eq", N.T_WALK, nf); jcmp(a, MODE, "eq", N.T_END, nf); jcmp(a, F["X"], "gt", 98, nf)
    a.movrr(T, ROUND); a.ad(0x06, 0)
    a.movrr0(0x06, T); a.ad(0x06, 1)                     # cast = round + 1
    a.movrr(T, F["POSE"]); a.movrr0(0x07, T); a.movrr(T, F["X"]); a.movrr0(0x05, T); a.cal("blit")
    a.label(nf)
    o1, o2, o3, o4, o5 = L(), L(), L(), L(), L()
    jcmp(a, MODE, "ne", N.T_SB, o1)
    a.cal("strip")
    sh, pk = L(), L()
    jcmp(a, SK, "ge", N.SHOW, sh)
    # header: HEAD[round*4 + kind], bites (round*4+kind)*2 + 0/1
    tab(a, T, A["R4"], ROUND); a.movrr0(Z1, T); a.movrr(T, Z1); a.addrr(T, KIND); a.movrr0(0x0E, T)
    str_call_tab(a, A["S_HEAD"], 0x0E, 0, 1, True)
    a.movrr(T, 0x0E); a.addrr(T, 0x0E); a.movrr0(0x0E, T)
    str_call_tab(a, A["S_BITE"], 0x0E, 1, 1, True)
    a.ad(0x0E, 1)
    str_call_tab(a, A["S_BITE"], 0x0E, 2, 1, True)
    a.rtn()
    a.label(sh)
    jcmp(a, SK, "ge", N.SHOW + N.PICK, pk)
    # the options, one highlighted if chosen; the timer
    for i, opt in enumerate((OPT0, OPT1, OPT2)):
        hl, dn = L(), L()
        jcmp(a, CHOSEN, "eq", i, hl)
        str_call(a, ids[f"N{i + 1}"], i, 1, True); str_call_tab(a, A["S_REPLY"], opt, i, 9, True); a.jmp(dn)
        a.label(hl)
        a.ld0(Z1, i); a.cal("hilite")
        str_call(a, ids[f"N{i + 1}"], i, 1, False); str_call_tab(a, A["S_REPLY"], opt, i, 9, False)
        a.label(dn)
    a.cal("timer")
    a.rtn()
    a.label(pk)
    str_call(a, ids["CB"], 0, 1, True)
    nc, dn = L(), L()
    jcmp(a, CHOSEN, "eq", 255, nc)
    a.movrr(T, CHOSEN); a.movrr0(Z1, T)
    # reply id = opts[chosen]
    c1, c2, cd = L(), L(), L()
    jcmp(a, Z1, "eq", 1, c1); jcmp(a, Z1, "eq", 2, c2); mv00(a, 0x0E, OPT0); a.jmp(cd)
    a.label(c1); mv00(a, 0x0E, OPT1); a.jmp(cd)
    a.label(c2); mv00(a, 0x0E, OPT2)
    a.label(cd)
    str_call_tab(a, A["S_REPLY"], 0x0E, 1, 1, True); a.jmp(dn)
    a.label(nc); str_call(a, ids["DOTS"], 1, 1, True)
    a.label(dn)
    ok = L(); dn3 = L()
    a.movrr(T, CHOSEN); a.subrr(T, RIGHT); a.jmp(ok, cc="NZ", neg=True)
    str_call(a, ids["OOF"], 2, 1, True); a.rtn()
    a.label(ok); str_call(a, ids["NAILED"], 2, 1, True); a.rtn()
    a.label(o1)
    jcmp(a, MODE, "ne", N.T_KO, o2)
    jcmp(a, END, "le", 6, o5)
    a.cal("strip")
    won = L()
    jz(a, F["HP"], won); str_call(a, ids["BINNED"], 1, 1, True); a.rtn()
    a.label(won); str_call(a, ids["BINTHERE"], 1, 1, True); a.rtn()
    a.label(o2)
    jcmp(a, MODE, "ne", N.T_END, o3)
    a.cal("strip"); str_call(a, ids["EST1"], 0, 1, True); str_call(a, ids["EST2"], 1, 1, True); a.rtn()
    a.label(o3)
    jcmp(a, MODE, "eq", N.T_WALK, o4)
    jcmp(a, TT, "ge", 8, o5)
    a.cal("strip"); str_call_tab(a, A["S_ROUNDB"], ROUND, 1, 1, True); a.rtn()
    a.label(o5)
    # (KO with end <= 6 also lands here: the HUD)
    a.cal("hud")
    a.label(o4); a.rtn()


def fb_row(b, col): return FB + STRIDE * b + XOFF + col


def emit_fills(a, A):
    """street: the background; strip: rows 0-16 black; hilite: clear line Z1's rows (cols 0-92);
    hud: clear rows 0-5, names and health bars; timer: the right-edge bar."""
    # street: band b <- BG[b][scroll ..]
    a.label("street")
    for b in range(8):
        base = A["BG"] + 144 * b
        a.ld(0x5A, base & 0xFF); a.ld(0x5B, base >> 8); a.movrr0(0x02, 0x40) if False else None
        a.movrr(T, SCROLL); a.ld0(0x1A - 0x18 + 0x02, 0) if False else None
        a.movrr0(0x02, T) if False else None
        mv00(a, 0x02, SCROLL); a.ld0(0x03, 0); a.addm(0x5A, 0x02, 2)
        set_i(a, 0, 0x5A, 0x5B)
        dst = fb_row(b, 0) - 1
        a.ldw(2, dst)
        for _ in range(12):
            a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2)
    a.rtn()

    def row_op(b, mask, op, ncols=96):
        """Band b, columns 0..ncols-1: OR mask, or AND ~mask."""
        v = mask if op == "or" else (~mask & 0xFF)
        for r in range(8): a.ld0(0x08 + r, v)
        a.ldw(0, fb_row(b, 0)); a.ldw(2, fb_row(b, 0) - 1)
        full, rem = divmod(ncols, 8)
        for _ in range(full):
            a.ldm(0x48, 0x4F, ireg=0)
            (a.orm if op == "or" else a.andm)(0x48, 0x08, 8)
            a.stm(0x48, 0x4F, ireg=2)
        if rem:
            a.ldm(0x48, 0x48 + rem - 1, ireg=0)
            (a.orm if op == "or" else a.andm)(0x48, 0x08, rem)
            a.stm(0x48, 0x48 + rem - 1, ireg=2)

    a.label("strip")
    for b in range(3): row_op(b, N.rows_mask(0, 17, b), "or")
    a.rtn()
    a.label("hilite")
    for i, (y0, y1) in enumerate(N.LINE_ROWS):
        nx = L()
        jcmp(a, Z1, "ne", i, nx)
        for b in range(3):
            m = N.rows_mask(y0, y1, b)
            if m: row_op(b, m, "and", 93)
        a.rtn()
        a.label(nx)
    a.rtn()
    a.label("timer")
    # j = sk - SHOW; bytes TIMER[3j..3j+2]
    a.movrr(T, SK); a.sb(T, N.SHOW); a.movrr0(Z1, T); a.movrr(T, Z1); a.addrr(T, Z1); a.addrr(T, Z1); a.movrr0(Z1, T)
    tab(a, 0x40, A["TIMER"], Z1); a.ad(Z1, 1); tab(a, 0x41, A["TIMER"], Z1); a.ad(Z1, 1); tab(a, 0x42, A["TIMER"], Z1)
    for x in (N.W - 2, N.W - 1):
        a.movrr0(Z0, 0x40); a.ldw(1, fb_row(0, x)); a.st_io(Z0, 1, 0)
        a.movrr0(Z0, 0x41); a.ldw(1, fb_row(1, x)); a.st_io(Z0, 1, 0)
        a.ldw(1, fb_row(2, x)); a.ld_io(Z0, 1, 0); a.movrr(T, Z0); a.an(T, ~N.rows_mask(0, 17, 2) & 0xFF)
        a.movrr0(Z0, 0x42); a.orrr(T, Z0); a.movrr0(Z0, T); a.st_io(Z0, 1, 0)
    a.rtn()
    a.label("hud")
    row_op(0, N.rows_mask(0, 6, 0), "and")
    str_call(a, A["_COUNT"], 0, 1, False) if "_COUNT" in A else None
    a.rtn()


def emit_hud_body(a, A, ids):
    """The rest of the HUD (names and bars), after hud's clear."""
    a.label("hud2")
    C, F = CF, FF
    str_call(a, ids["COUNT"], 0, 1, False)
    tab(a, T, A["TAGX"], ROUND); a.movrr0(TX, T)
    tab(a, T, A["S_TAG"], ROUND); a.movrr0(TSTR, T); a.ld0(TLINE, 0); a.cal("text_b")
    r13, r2 = N.BIT[1] | N.BIT[3], N.BIT[2]
    for P, x0, rev in ((C, 22, False), (F, 53, True)):
        # n = hp // 5 (bank-0 $0C)
        a.movrr(T, P["HP"]); a.movrr0(Z1, T); a.ld0(0x0C, 0)
        lp, dn = L(), L()
        a.label(lp); a.movrr(T, Z1); a.sb(T, 5); a.jmp(dn, cc="C"); a.movrr0(Z1, T); a.ad(0x0C, 1); a.jmp(lp)
        a.label(dn)
        if rev:                                          # the foe's bar fills from the right: x >= 20 - n
            a.ld(T, 20); a.subrr(T, 0x0C); a.movrr0(0x0C, T)
        a.ldw(1, fb_row(0, x0)); a.ld0(0x0D, 0)          # x
        lp2, nofill, nx = L(), L(), L()
        a.label(lp2)
        a.ld_io(Z0, 1, 0); a.movrr(T, Z0); a.ld0(Z1, r13); a.orrr(T, Z1)
        a.movrr(U, 0x0D); a.subrr(U, 0x0C)
        if rev: a.jmp(nofill, cc="C")
        else: a.jmp(nofill, cc="C", neg=True)
        a.ld0(Z1, r2); a.orrr(T, Z1)
        a.label(nofill)
        a.movrr0(Z0, T); a.st_io(Z0, 1, 0); a.adw(1, 1)
        a.ad(0x0D, 1); jcmp(a, 0x0D, "lt", 20, lp2)
    a.rtn()


def emit_blit(a, A):
    """blit: sprite (cast $06, pose $07) with the fighter at screen column $05."""
    a.label("blit")
    # index = cast*10 + pose
    a.movrr(T, 0x06); a.addrr(T, 0x06); a.movrr0(Z1, T)               # 2c
    a.movrr(T, Z1); a.addrr(T, Z1); a.addrr(T, Z1); a.addrr(T, Z1); a.addrr(T, Z1); a.addrr(T, 0x07); a.movrr0(Z1, T)
    tab(a, 0x5C, A["SPL"], Z1); tab(a, 0x5D, A["SPH"], Z1)
    set_i(a, 0, 0x5C, 0x5D)
    a.ldm(0x40, 0x43, ireg=0)                                           # dx, groups, b0, nb
    # address of band b0, column x + dx: ROWS[b0] + XOFF + x + dx
    a.movrr0(0x04, 0x42)                                                # b0 (bank0 $04)
    a.movrr0(0x0B, 0x41); a.movrr0(0x0A, 0x43)                          # groups $0B, bands left $0A
    a.ld(0x5A, (FB + XOFF) & 0xFF); a.ld(0x5B, (FB + XOFF) >> 8)
    lp, dn = L(), L()
    a.label(lp); jz(a, 0x04, dn); a.ld0(0x02, STRIDE); a.ld0(0x03, 0); a.addm(0x5A, 0x02, 2); a.ad(0x04, 0xFF); a.jmp(lp)
    a.label(dn)
    # + x + dx (dx signed: x + dx is always 0..255 here, and >= 0)
    a.movrr(T, 0x05); a.movrr0(Z0, 0x40); a.addrr(T, Z0); a.movrr0(0x02, T); a.ld0(0x03, 0)
    a.addm(0x5A, 0x02, 2)
    bl, gl = L(), L()
    a.label(bl)
    set_i(a, 1, 0x5A, 0x5B)                                             # load pointer
    a.movrr0(0x3A, 0x5A); a.movrr0(Z0, 0x5B); a.movrr(0x7A, Z0); a.sbw(2, 1)   # store pointer (pre-increment)
    a.movrr(T, 0x0B); a.movrr0(0x0C, T)                                 # groups left
    a.label(gl)
    a.ldm(0x48, 0x4B, ireg=1)
    a.ldm(0x00, 0x03, ireg=0, bank1=False); a.ldm(0x08, 0x0B - 0 if False else 0x0B, ireg=0, bank1=False) if False else None
    a.ldm(0x10 - 0x10 + 0x00 + 0x00, 0x03, ireg=0, bank1=False) if False else None
    a.andm(0x48, 0x00, 4)
    a.ldm(0x08, 0x0B, ireg=0, bank1=False)
    a.orm(0x48, 0x08, 4)
    a.stm(0x48, 0x4B, ireg=2)
    a.ad(0x0C, 0xFF); jnz(a, 0x0C, gl)
    a.ld0(0x02, STRIDE); a.ld0(0x03, 0); a.addm(0x5A, 0x02, 2)
    a.ad(0x0A, 0xFF); jnz(a, 0x0A, bl)
    a.rtn()


def emit_text(a, A):
    """text_b / text_w: string TSTR on line TLINE from column TX, ink black (OR) or white (clear)."""
    for white in (False, True):
        a.label("text_w" if white else "text_b")
        tab(a, 0x5C, A["STRL"], TSTR); tab(a, 0x5D, A["STRH"], TSTR)
        set_i(a, 2, 0x5C, 0x5D)                                         # I2: the string
        # I1 = row of the line's first band + column TX
        l2, ld = L(), L()
        a.ld(0x52, fb_row(0, 0) & 0xFF); a.ld(0x53, fb_row(0, 0) >> 8)
        jcmp(a, TLINE, "ne", 2, ld)
        a.ld(0x52, fb_row(1, 0) & 0xFF); a.ld(0x53, fb_row(1, 0) >> 8)
        a.label(ld)
        mv00(a, 0x02, TX); a.ld0(0x03, 0); a.addm(0x52, 0x02, 2)
        set_i(a, 1, 0x52, 0x53)
        lp, dn = L(), L()
        a.label(lp)
        a.ldm(0x50, 0x50, ireg=2); a.movrr0(Z0, 0x50)
        a.movrr(T, Z0); a.an(T, 0xFF); a.jmp(dn, cc="NZ", neg=True)
        a.sb(T, 32); a.movrr0(Z1, T)
        tab(a, 0x5C, A["GLL"], Z1); tab(a, 0x5D, A["GLH"], Z1)
        set_i(a, 0, 0x5C, 0x5D)
        n1, n2 = L(), L()
        jcmp(a, TLINE, "ne", 1, n1); a.adw(0, 6)
        a.label(n1)
        jcmp(a, TLINE, "ne", 2, n2); a.adw(0, 12)
        a.label(n2)
        a.ldm(0x40, 0x45, ireg=0)                                       # glyph: 3 bytes this band, 3 the next
        for c in range(3): a.ld_io(0x00 + c, 1, c); a.ld_io(0x03 + c, 1, STRIDE + c)
        if white:
            a.invm(0x40, 0x45); a.andm0(0x00, 0x40, 3); a.andm0(0x03, 0x43, 3)
        else:
            a.orm0(0x00, 0x40, 3); a.orm0(0x03, 0x43, 3)
        for c in range(3): a.st_io(0x00 + c, 1, c); a.st_io(0x03 + c, 1, STRIDE + c)
        a.adw(1, 4); a.jmp(lp)
        a.label(dn); a.rtn()


def emit_lcd(a, A):
    """lcd: send the frame (or, with Z0 = 1, the title image) to the LCD."""
    a.label("lcd")
    tl = L()
    jnz(a, Z0, tl)
    for bank in (0, 1):
        D.gfx_cmd(a, bank)
        for band in range(4):
            a.ldw(0, fb_row(4 * bank + band, 0))
            for _ in range(12): a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT)
    a.rtn()
    a.label(tl)
    for bank in (0, 1):
        D.gfx_cmd(a, bank)
        a.ldw(0, A["TITLE"] + 384 * bank)
        for _ in range(48): a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT)
    a.rtn()
