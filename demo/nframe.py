#!/usr/bin/env python3
"""Native frame loop for the Euro demo (FX-7000G): the beat engine, the screen buffer and the LCD send
with horizontal shake and whole-screen invert.  A test scene (kick and snare meters)
stands in for the real scenes; test() checks the LCD pixel for pixel against twin(), the same logic in
Python, and reports cycles a frame.

RAM buffer: band b at BUF + 128 b; screen column c at offset 8 + c (8 guard bytes of white either side,
so a shake of up to 8 columns reads white at the edge).  Bytes are already in LCD order.

Per frame:
  beat      every 6th frame read the song (one byte a beat: kick, snare, accent, bar-invert, strong shake;
            scene on a second page).  Kick and snare ages count frames since the hit; tables give the
            envelope, shake and meter lengths from the age.
  scene     draws into the buffer (here: two meters).
  send      8 bands x 12 runs of LDM 8 / STLEM 8, started 8 -/+ shake bytes in (horizontal shake,
            alternating sign each frame), through XRM with $FF when the frame flashes.
"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "doom"), os.path.join(HERE, "..", "tools"), os.path.join(HERE, "..", "frak")):
    sys.path.insert(0, p)
import euro as E, nbreak as BR, npump as PU, ntag as TG, nscratch as SC
import native as N, ngame as G
from asm import Asm, CMD, DAT

FPB = E.FPB
BUF = 0x4000                               # 8 bands x 128
SCENES = [name for name, _ in E.SONG]
NB = sum(n for _, n in E.SONG)

# song flags (one byte a beat)
KICK, SNARE, ACCENT, BARINV, STRONG = 1, 2, 4, 8, 16
AGEMAX = 16                                # every envelope is 0 from age 12; ages stop at 16

# bank-1 state
SUBC, CUR, ACCF, PAR, SHK, L0, L1, INVF, FR, KB, SB_ = 0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A
SCN, FRH = 0x6B, 0x6C
# bank-0 state
KAGE, SAGE, BEAT, T0, S0, XA, T1, C80, G0, OLD, IDX = 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A
KINDS = {"break": 1, "invert": 1, "pump": 2, "tag": 3, "scratch": 4}
KIND = [KINDS.get(n, 0) for n in SCENES]


# ------------------------------------------------------------------ the tables (shared with twin())
def song():
    flags, scene = bytearray(256), bytearray(256)
    b = 0
    for si, (name, nb) in enumerate(E.SONG):
        for _ in range(nb):
            c = E.KICK[b % 16]
            v = 0
            if c in "KA": v |= KICK
            if c == "S": v |= SNARE
            if c == "A" and name != "tag": v |= ACCENT
            if name == "invert" and b % 8 < 4: v |= BARINV
            if name in ("pump", "invert"): v |= STRONG
            flags[b], scene[b] = v, si
            b += 1
    return flags, scene


def env_tables():
    kick = [math.exp(-a / 3) if a < 12 else 0.0 for a in range(AGEMAX + 1)]
    snare = [math.exp(-a / 2.5) if a < 12 else 0.0 for a in range(AGEMAX + 1)]
    strong = bytes(round(2 * k) for k in kick)
    weak = bytes(round(1 * k) for k in kick)
    kbar = bytes(round(96 * k) for k in kick)
    sbar = bytes(round(96 * s) for s in snare)
    return strong, weak, kbar, sbar


class Datas:
    def __init__(self): self.br = BR.Data(); self.pu = PU.Data(); self.tg = TG.Data(); self.sc = SC.Data()


# ------------------------------------------------------------------ Python twin of the native loop
def twin(nframes, start=0, D=None):
    """Screen (64 x 96, 1 = dark) after nframes frames, starting at beat start."""
    flags, scene = song(); strong, weak, kbar, sbar = env_tables()
    D = D or Datas()
    buf = bytearray(1024); tst = TG.State()
    kage = sage = AGEMAX; beat = start; sub = 0; par = 0; cur = 0; scn = 0; old = 255; g = 0
    for f in range(nframes):
        kage = min(kage + 1, AGEMAX); sage = min(sage + 1, AGEMAX)
        acc = 0
        if sub == 0:
            sub = 6; cur = flags[beat]; scn = scene[beat]; beat += 1
            if scn != old: g = 255; old = scn
            if cur & KICK: kage = 0
            if cur & SNARE: sage = 0
            if cur & ACCENT: acc = 1
        sub -= 1
        shk = (strong if cur & STRONG else weak)[kage]
        par ^= 1
        start = 8 + shk if par else 8 - shk
        inv = bool(acc) ^ ((cur & BARINV) != 0)
        g = (g + 1) & 255
        if KIND[scn] == 1:
            BR.twin(buf, D.br, g, kage, sage)
        elif KIND[scn] == 2:
            PU.twin(buf, D.pu, g, kage)
        elif KIND[scn] == 3:
            TG.twin(buf, D.tg, tst, g, kage)
        elif KIND[scn] == 4:
            SC.twin(buf, D.sc, g, kage, D.tg.rows)
        else:                                           # scenes not built yet: the test meters
            for band, n in ((7, kbar[kage]), (6, sbar[sage])):
                for c in range(96): buf[128 * band + 8 + c] = 0xFF if c < n else 0
    scr = np.zeros((64, 96), np.uint8)
    for y in range(64):
        b, r = divmod(y, 8); bit = 3 - r if r < 4 else 11 - r
        for x in range(96):
            scr[y, x] = (buf[128 * b + start + x] >> bit) & 1
    return scr ^ (1 if inv else 0)


# ------------------------------------------------------------------ native code
def emit(a, T, nframes, start=0):
    a.label("START")
    a.pst("IE", 0); a.pst("IF", 0x01); a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)      # display on
    for i in range(8): a.ld0(0x08 + i, 0xFF)                                          # invert mask
    a.ldw(2, BUF - 1)
    a.ldm_fill(0x48, 0x4F, 0); a.ld(0x57, 128)                                         # clear the buffer
    a.label("clr0"); a.stm(0x48, 0x4F, ireg=2); a.sb(0x57, 1); a.jmp("clr0", cc="NZ")
    a.ld0(KAGE, AGEMAX); a.ld0(SAGE, AGEMAX); a.ld0(BEAT, start); a.ld0(OLD, 255); a.ld0(C80, 0x80); a.ld(SUBC, 0); a.ld(PAR, 0); a.ld(CUR, 0)
    a.ld(FR, nframes & 0xFF); a.ld(FRH, (nframes >> 8) + (1 if nframes & 0xFF else 0))
    a.label("A")
    a.label("FRAME")
    # ---- beat engine
    for r in (KAGE, SAGE):                                 # ages count up to AGEMAX and stay there
        a.ad(r, 1); a.movrr(0x5D, r); a.sb(0x5D, AGEMAX + 1); a.jmp(f"age{r}", cc="C"); a.ld0(r, AGEMAX); a.label(f"age{r}")
    a.ld(ACCF, 0)
    a.an(SUBC, 0xFF); a.jmp("nobeat", cc="NZ")
    a.ld(SUBC, 6)
    a.ldw(0, T["flags"]); a.ld_ro(CUR, BEAT, ireg=0)
    a.ldw(0, T["scene"]); a.ld_ro(SCN, BEAT, ireg=0)
    a.ad(BEAT, 1)
    a.movrr0(T0, SCN); a.movrr(0x5D, T0); a.subrr(0x5D, OLD); a.jmp("same", cc="NZ", neg=True)
    a.ld0(G0, 255); a.movrr0(OLD, SCN)
    a.label("same")
    a.bit_i(CUR, KICK); a.jmp("nok", cc="NZ"); a.ld0(KAGE, 0); a.label("nok")
    a.bit_i(CUR, SNARE); a.jmp("nos", cc="NZ"); a.ld0(SAGE, 0); a.label("nos")
    a.bit_i(CUR, ACCENT); a.jmp("noa", cc="NZ"); a.ld(ACCF, 1); a.label("noa")
    a.label("nobeat")
    a.sb(SUBC, 1)
    # ---- shake and invert for this frame
    a.ldw(0, T["weak"]); a.bit_i(CUR, STRONG); a.jmp("weak", cc="NZ"); a.ldw(0, T["strong"]); a.label("weak")
    a.ld_ro(SHK, KAGE, ireg=0); a.movrr0(S0, SHK)
    a.ld(L0, 8); a.xr(PAR, 1); a.jmp("pneg", cc="NZ", neg=True)
    a.addrr(L0, S0); a.jmp("pdone")
    a.label("pneg"); a.subrr(L0, S0)
    a.label("pdone")
    a.movrr0(T0, L0); a.ad(T0, 128); a.movrr(L1, T0)
    a.movrr0(T0, ACCF); a.movrr(INVF, T0)
    a.bit_i(CUR, BARINV); a.jmp("nobi", cc="NZ"); a.xr(INVF, 1); a.label("nobi")
    # ---- scene
    a.ad(G0, 1)
    a.ldw(0, T["kind"]); a.movrr0(T0, SCN); a.ld_ro(0x5D, T0, ireg=0)
    a.sb(0x5D, 1); a.jmp("k1", cc="NZ"); a.cal("BREAK"); a.jmp("drawn")
    a.label("k1"); a.sb(0x5D, 1); a.jmp("k2", cc="NZ"); a.cal("PUMP"); a.jmp("drawn")
    a.label("k2"); a.sb(0x5D, 1); a.jmp("k3", cc="NZ"); a.cal("TAG"); a.jmp("drawn")
    a.label("k3"); a.sb(0x5D, 1); a.jmp("k4", cc="NZ"); a.cal("SCRATCH"); a.jmp("drawn")
    a.label("k4")                                          # scenes not built yet: kick and snare meters
    a.ldw(0, T["kbar"]); a.ld_ro(KB, KAGE, ireg=0)
    a.ldw(0, T["sbar"]); a.ld_ro(SB_, SAGE, ireg=0)
    for band, n in ((7, KB), (6, SB_)):
        a.ldw(2, BUF + 128 * band + 7); a.ld(0x57, 96); a.movrr0(T0, n); a.movrr(0x56, T0)
        a.cal("METER")
    a.label("drawn")
    # ---- pacing: burn the cycles this frame's drawing left over (pad[SUBC][BEAT], measured by pace())
    a.movrr0(T0, SUBC)
    a.ldw(0, T["padlo"]); a.ld_ro(0x54, T0, ireg=0); a.ldw(0, T["padhi"]); a.ld_ro(0x55, T0, ireg=0)
    a.movrr0(0x38, 0x54); a.movrr0(T1, 0x55); a.movrr(0x78, T1)
    a.ld_ro(0x5D, BEAT, ireg=0)
    a.an(0x5D, 0xFF); a.jmp("padded", cc="NZ", neg=True)
    a.label("pad_o"); a.ld(0x57, PADK)
    a.label("pad_i"); a.sb(0x57, 1); a.jmp("pad_i", cc="NZ")
    a.sb(0x5D, 1); a.jmp("pad_o", cc="NZ")
    a.label("padded")
    # ---- send
    a.an(INVF, 0xFF); a.jmp("sendinv", cc="NZ")
    send(a, "SEND"); a.jmp("sent")
    a.label("sendinv"); send(a, "SENDI")
    a.label("sent")
    if nframes:
        a.sb(FR, 1); a.jmp("FRAME", cc="NZ"); a.sb(FRH, 1); a.jmp("FRAME", cc="NZ")
        a.label("B"); a.jmp("B")
    else:
        a.jmp("FRAME"); a.label("B"); a.jmp("B")
    # ---- subroutines
    a.label("METER")                                       # IZ = row - 1, $56 = lit columns, $57 = 96
    a.label("m1"); a.an(0x56, 0xFF); a.jmp("m2", cc="NZ", neg=True)
    a.ld(0x5E, 0xFF); a.st_inc(0x5E, 2); a.sb(0x56, 1); a.sb(0x57, 1); a.jmp("m1")
    a.label("m2"); a.ld(0x5E, 0)
    a.label("m3"); a.an(0x57, 0xFF); a.jmp("m4", cc="NZ", neg=True)
    a.st_inc(0x5E, 2); a.sb(0x57, 1); a.jmp("m3")
    a.label("m4"); a.rtn()
    emit_rblit(a); emit_blit(a, "BLIT", False); emit_blit(a, "XBLIT", True); emit_blit(a, "OBLIT", "or")
    emit_break(a, T); emit_pump(a, T); emit_tag(a, T); emit_scratch(a, T); emit_glint(a, T)
    for name, inv in (("BAND", False), ("BANDI", True)):
        a.label(name)
        for _ in range(12):
            a.ldm(0x48, 0x4F, ireg=0)
            if inv: a.xrm(0x48, 0x08)
            a.stlem(0x48, 0x4F, DAT)
        a.rtn()


def emit_blit(a, name, xor):
    """I0 = sprite [lo, hi, nbands, nchunks, data], XA (bank 0) = column.  Masked: dst = dst & keep | ink;
    XOR: dst ^= data.  IY reads the band, IZ writes it back."""
    a.label(name)
    a.ldm(0x50, 0x53, ireg=0)
    a.addrr(0x50, XA); a.movrr0(T0, 0x51)
    a.label(name + "_b")
    a.movrr0(0x39, 0x50); a.movrr0(0x3A, 0x50); a.movrr(0x79, T0); a.movrr(0x7A, T0); a.sbw(2, 1)
    a.movrr0(T1, 0x53); a.movrr(0x54, T1)
    a.label(name + "_c")
    a.ldm(0x48, 0x4F, ireg=1)
    a.ldm(0x00, 0x07, ireg=0, bank1=False)
    if xor == "or": a.orm(0x48, 0x00)
    elif xor: a.xrm(0x48, 0x00)
    else:
        a.andm(0x48, 0x00); a.ldm(0x00, 0x07, ireg=0, bank1=False); a.orm(0x48, 0x00)
    a.stm(0x48, 0x4F, ireg=2)
    a.sb(0x54, 1); a.jmp(name + "_c", cc="NZ")
    a.sb(0x52, 1); a.jmp(name + "_x", cc="NZ", neg=True)
    a.addrr(0x50, C80); a.jmp(name + "_b", cc="C", neg=True)
    a.ad(T0, 1); a.jmp(name + "_b")
    a.label(name + "_x"); a.rtn()


def emit_rblit(a):
    """I0 = run-length sprite [base lo, base hi, nbands] + per band [nruns] + per run [col, n, (keep, ink) x n];
    XA (bank 0) = anchor column + 32.  dst = dst & keep | ink, a byte at a time (IY reads, IZ writes)."""
    a.label("RBLIT")
    a.ldm(0x58, 0x5A, ireg=0)
    a.movrr(0x5E, XA); a.movrr0(0x10, 0x5E); a.ld0(0x11, 0); a.addm(0x58, 0x10, 2)    # base + anchor
    a.label("rb_band")
    a.ldm(0x5B, 0x5B, ireg=0); a.an(0x5B, 0xFF); a.jmp("rb_next", cc="NZ", neg=True)
    a.label("rb_run")
    a.ldm(0x10, 0x10, ireg=0, bank1=False); a.ldm(0x5C, 0x5C, ireg=0)
    a.movrr0(T1, 0x58); a.movrr(0x50, T1); a.movrr0(T1, 0x59); a.movrr(0x51, T1)
    a.addm(0x50, 0x10, 2)
    a.movrr0(0x39, 0x50); a.movrr0(0x3A, 0x50); a.movrr0(T1, 0x51); a.movrr(0x79, T1); a.movrr(0x7A, T1); a.sbw(2, 1)
    a.label("rb_byte")
    a.ldm(0x00, 0x01, ireg=0, bank1=False); a.ldm(0x5D, 0x5D, ireg=1)
    a.andrr(0x5D, 0x00); a.orrr(0x5D, 0x01); a.st_inc(0x5D, 2)
    a.sb(0x5C, 1); a.jmp("rb_byte", cc="NZ")
    a.sb(0x5B, 1); a.jmp("rb_run", cc="NZ")
    a.label("rb_next")
    a.sb(0x5A, 1); a.jmp("rb_x", cc="NZ", neg=True)
    a.ld0(0x10, 0x80); a.addm(0x58, 0x10, 2); a.jmp("rb_band")             # next band: base + 128
    a.label("rb_x"); a.rtn()


def sprite_ptr(a, T, page, idx_from):
    """I0 <- sprite address number (page[idx] + base) from the address page (lo +0, hi +128)."""
    a.ldw(0, T[page]); a.ld_ro(0x50, idx_from, ireg=0)
    a.movrr0(IDX, 0x50)
    idx_ptr(a, T)


def idx_ptr(a, T):
    """I0 <- the address of sprite number IDX (bank 0)."""
    a.ldw(0, T["sprlo"]); a.ld_ro(0x54, IDX, ireg=0); a.ldw(0, T["sprhi"]); a.ld_ro(0x55, IDX, ireg=0)
    a.movrr0(0x38, 0x54); a.movrr0(T1, 0x55); a.movrr(0x78, T1)


def emit_break(a, T):
    a.label("BREAK")
    a.ldm_fill(0x48, 0x4F, 0); a.ldw(2, BUF - 1); a.ld(0x57, 96)
    a.label("bk_clr"); a.stm(0x48, 0x4F, ireg=2); a.sb(0x57, 1); a.jmp("bk_clr", cc="NZ")
    a.ldw(0, T["kb"]); a.ld(0x57, 32)
    a.label("bk_kb"); a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.sb(0x57, 1); a.jmp("bk_kb", cc="NZ")
    a.ld0(XA, 0)
    for slot in ("w1", "w2"):
        a.ldw(0, T[slot]); a.ld_ro(0x50, G0, ireg=0); a.sb(0x50, BR.NOKEY); a.jmp(f"bk_n{slot}", cc="NZ", neg=True)
        sprite_ptr(a, T, slot, G0); a.ld0(XA, 0); a.cal("XBLIT")
        a.label(f"bk_n{slot}")
    a.movrr(0x50, SAGE); a.sb(0x50, 2); a.jmp("bk_nb", cc="C", neg=True)
    sprite_ptr(a, T, "bk", G0); a.ld0(XA, 0); a.cal("XBLIT")
    a.label("bk_nb")
    a.ldw(0, T["dx"]); a.ld_ro(0x56, G0, ireg=0)
    sprite_ptr(a, T, "pose", G0); a.movrr0(XA, 0x56); a.ad(XA, 32); a.cal("RBLIT")
    a.ldw(0, T["tx"]); a.ld_ro(0x56, G0, ireg=0)
    sprite_ptr(a, T, "tv", KAGE); a.movrr0(XA, 0x56); a.cal("BLIT")
    a.rtn()


def emit_pump(a, T):
    a.label("PUMP")
    # rays: left half from phase k, right half from phase -k read backwards
    a.ldw(0, T["ph"]); a.ld_ro(0x50, G0, ireg=0); a.movrr0(IDX, 0x50); a.ad(IDX, 64)
    idx_ptr(a, T)
    a.ldw(2, BUF + 7); a.ld(0x46, 8)                       # left halves: 8 bands x 48 bytes
    a.label("pu_l"); a.ld(0x47, 6)
    a.label("pu_lc"); a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.sb(0x47, 1); a.jmp("pu_lc", cc="NZ")
    a.adw(2, 80); a.sb(0x46, 1); a.jmp("pu_l", cc="NZ")
    a.ldw(0, T["ph"]); a.ld_ro(0x50, G0, ireg=0); a.movrr0(IDX, 0x50)
    a.ldw(0, T["mirror"]); a.ld_ro(0x54, IDX, ireg=0); a.ad(IDX, 128); a.ld_ro(0x55, IDX, ireg=0)
    a.movrr0(0x38, 0x54); a.movrr0(T1, 0x55); a.movrr(0x78, T1)            # phase -k, band 0, column 40
    a.ldw(2, BUF + 8 + 47); a.ld(0x46, 8)                  # right halves: 8 bytes forwards, stored backwards
    a.label("pu_r"); a.ld(0x47, 6)
    a.label("pu_rc"); a.ldm(0x48, 0x4F, ireg=0)
    for r in range(0x4F, 0x47, -1): a.st_inc(r, 2)
    a.sbw(0, 16); a.sb(0x47, 1); a.jmp("pu_rc", cc="NZ")
    a.adw(0, 96); a.adw(2, 80); a.sb(0x46, 1); a.jmp("pu_r", cc="NZ")
    a.ld0(XA, 0)
    sprite_ptr(a, T, "bq", KAGE); a.cal("OBLIT")
    sprite_ptr(a, T, "wi", G0); a.ld0(XA, 0); a.cal("BLIT")
    a.rtn()


def emit_tag(a, T):
    a.label("TAG")
    a.movrr(0x5D, G0); a.an(0x5D, 0xFF); a.jmp("tg_delta", cc="NZ")
    # first frame: clear the background, lay the bricks, start the change stream
    a.ldm_fill(0x48, 0x4F, 0); a.ldw(2, TG.BGRAM - 1); a.ld(0x57, 128)
    a.label("tg_clr"); a.stm(0x48, 0x4F, ireg=2); a.sb(0x57, 1); a.jmp("tg_clr", cc="NZ")
    for b in range(8):
        a.ldw(2, TG.BGRAM + 128 * b + 7); a.ld(0x57, 8)
        a.label(f"tg_br{b}")
        a.ldw(0, T["bricks"] + 12 * b); a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2)
        a.ldm(0x48, 0x4B, ireg=0); a.stm(0x48, 0x4B, ireg=2); a.sb(0x57, 1); a.jmp(f"tg_br{b}", cc="NZ")
    a.ld(0x6D, T["deltas"] & 0xFF); a.ld(0x6E, T["deltas"] >> 8); a.jmp("tg_copy")
    # later frames: this frame's runs of changes
    a.label("tg_delta")
    a.movrr0(0x38, 0x6D); a.movrr0(T1, 0x6E); a.movrr(0x78, T1)
    a.ldm(0x43, 0x43, ireg=0); a.an(0x43, 0xFF); a.jmp("tg_dd", cc="NZ", neg=True)
    a.label("tg_run")
    a.ldm(0x10, 0x11, ireg=0, bank1=False); a.ldm(0x44, 0x44, ireg=0)
    a.ld(0x50, (TG.BGRAM - 1) & 0xFF); a.ld(0x51, (TG.BGRAM - 1) >> 8); a.addm(0x50, 0x10, 2)
    a.movrr0(0x3A, 0x50); a.movrr0(T1, 0x51); a.movrr(0x7A, T1)
    a.label("tg_byte"); a.ldm(0x45, 0x45, ireg=0); a.st_inc(0x45, 2); a.sb(0x44, 1); a.jmp("tg_byte", cc="NZ")
    a.sb(0x43, 1); a.jmp("tg_run", cc="NZ")
    a.label("tg_dd")
    a.movrr(0x6D, 0x38); a.movrr0(T1, 0x78); a.movrr(0x6E, T1)
    # the wall and piece to the screen buffer
    a.label("tg_copy")
    a.ldw(0, TG.BGRAM); a.ldw(2, BUF - 1); a.ld(0x57, 128)
    a.label("tg_cp"); a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.sb(0x57, 1); a.jmp("tg_cp", cc="NZ")
    # sparkles
    a.ldw(0, T["spk"]); a.ld_ro(0x42, G0, ireg=0)
    for j in range(5):
        a.bit_i(0x42, 1 << j); a.jmp(f"tg_s{j}", cc="NZ")
        a.ld0(IDX, 130 + j); idx_ptr(a, T); a.ld0(XA, 32); a.cal("RBLIT")
        a.label(f"tg_s{j}")
    # the writer: body, then arm
    a.ldw(0, T["col"]); a.ld_ro(0x43, G0, ireg=0); a.movrr0(T1, 0x43); a.movrr(0x44, T1)
    a.sb(0x44, TG.NONE); a.jmp("tg_nw", cc="NZ", neg=True)
    a.movrr0(XA, 0x43)
    a.ldw(0, T["bh"]); a.ld_ro(0x44, KAGE, ireg=0); a.movrr0(IDX, 0x44); idx_ptr(a, T); a.cal("RBLIT")
    a.ldw(0, T["bh8"]); a.ld_ro(0x44, KAGE, ireg=0); a.ldw(0, T["aq"]); a.ld_ro(0x45, G0, ireg=0)
    a.movrr0(T1, 0x45); a.addrr(0x44, T1); a.movrr0(IDX, 0x44); idx_ptr(a, T); a.cal("RBLIT")
    a.label("tg_nw")
    # spray mist: 16 points from the hand towards the nozzle
    a.ldw(0, T["mhx"]); a.ld_ro(0x55, G0, ireg=0); a.movrr0(T1, 0x55); a.movrr(0x44, T1)
    a.sb(0x44, TG.NONE); a.jmp("tg_nm", cc="NZ", neg=True)
    a.ldw(0, T["mhy"]); a.ld_ro(0x57, G0, ireg=0); a.ld(0x54, 128); a.ld(0x56, 128)
    for d, h, src, dst in ((0x52, 0x12, 0x55, 0x14), (0x52, 0x13, 0x57, 0x16)):
        a.ldw(0, T["mnx" if dst == 0x14 else "mny"]); a.ld_ro(d, G0, ireg=0)
        a.movrr0(h, src); a.subrr(d, h); a.ld(d + 1, 0)
        a.bit_i(d, 0x80); a.jmp(f"tg_p{dst}", cc="NZ"); a.ld(d + 1, 0xFF); a.label(f"tg_p{dst}")
        a.dium(d, d + 1); a.movrr0(dst, d); a.movrr0(dst + 1, d + 1)
    a.movrr(0x5D, G0); a.movrr0(0x18, 0x5D); a.an0(0x18, 15); a.ld(0x46, 16)
    a.label("tg_pt")
    a.addm(0x54, 0x14, 2); a.addm(0x56, 0x16, 2)
    a.ldw(0, T["nx"]); a.ld_ro(0x47, 0x18, ireg=0); a.movrr0(T1, 0x55); a.addrr(0x47, T1)
    a.movrr0(T1, 0x47); a.movrr(0x5F, T1); a.sb(0x5F, 96); a.jmp("tg_ps", cc="C", neg=True)
    a.ldw(0, T["ny"]); a.ld_ro(0x44, 0x18, ireg=0); a.movrr0(T1, 0x57); a.addrr(0x44, T1)
    a.movrr0(T1, 0x44); a.movrr(0x5F, T1); a.sb(0x5F, 64); a.jmp("tg_ps", cc="C", neg=True)
    a.movrr0(0x19, 0x44)
    a.ldw(0, T["rowlo"]); a.ld_ro(0x50, 0x19, ireg=0); a.movrr0(T1, 0x47); a.addrr(0x50, T1)
    a.ldw(0, T["rowhi"]); a.ld_ro(0x51, 0x19, ireg=0); a.ldw(0, T["rowbit"]); a.ld_ro(0x45, 0x19, ireg=0)
    a.movrr0(0x1A, 0x45)
    a.movrr0(0x39, 0x50); a.movrr0(0x3A, 0x50); a.movrr0(T1, 0x51); a.movrr(0x79, T1); a.movrr(0x7A, T1); a.sbw(2, 1)
    a.ldm(0x5D, 0x5D, ireg=1); a.orrr(0x5D, 0x1A); a.st_inc(0x5D, 2)
    a.label("tg_ps")
    a.ad(0x18, 1); a.an0(0x18, 15); a.sb(0x46, 1); a.jmp("tg_pt", cc="NZ")
    a.label("tg_nm")
    # 1985, once the piece is done
    a.movrr(0x5D, G0); a.sb(0x5D, 162); a.jmp("tg_x", cc="C")
    a.ldw(0, T["yv"]); a.ld_ro(0x44, KAGE, ireg=0); a.movrr0(IDX, 0x44); idx_ptr(a, T); a.ld0(XA, 32); a.cal("RBLIT")
    a.label("tg_x")
    a.rtn()


def emit_scratch(a, T):
    a.label("SCRATCH")
    # the static deck, with white guards
    a.ldm_fill(0x58, 0x5F, 0); a.ldw(0, T["deck"]); a.ldw(2, BUF - 1); a.ld(0x46, 8)
    a.label("sc_b"); a.stm(0x58, 0x5F, ireg=2); a.ld(0x47, 12)
    a.label("sc_c"); a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.sb(0x47, 1); a.jmp("sc_c", cc="NZ")
    a.stm(0x58, 0x5F, ireg=2); a.stm(0x58, 0x5F, ireg=2); a.stm(0x58, 0x5F, ireg=2)
    a.sb(0x46, 1); a.jmp("sc_b", cc="NZ")
    # the label at this angle
    a.ldw(0, T["ang"]); a.ld_ro(0x43, G0, ireg=0)
    a.ldw(0, T["lidx"]); a.movrr0(0x1B, 0x43); a.ld_ro(0x44, 0x1B, ireg=0); a.movrr0(IDX, 0x44); idx_ptr(a, T)
    for j in range(3):
        a.ldw(2, BUF + 128 * (SC.LY + j) + 8 + SC.LX - 1)
        a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2)
        a.ldm(0x48, 0x4A, ireg=0); a.stm(0x48, 0x4A, ireg=2)
    # three glints: step out from the centre, clear pixels from radius 11 to 26
    for k in (0, 21, 42):
        a.movrr0(0x1B, 0x43); a.ad(0x1B, k); a.an0(0x1B, 63); a.cal("GLINT")
    # the tone arm back on top, then the fader knob
    a.ld0(IDX, 189); idx_ptr(a, T); a.ld0(XA, 0); a.cal("OBLIT")
    a.ldw(0, T["fy"]); a.ld_ro(0x44, G0, ireg=0); a.movrr0(0x1B, 0x44)
    for lo, hi, v, tag in (("flo", "fhi", "fv0", "a"), ("flo2", "fhi2", "fv1", "b")):
        a.ldw(0, T[lo]); a.ld_ro(0x50, 0x1B, ireg=0); a.ldw(0, T[hi]); a.ld_ro(0x51, 0x1B, ireg=0)
        a.ldw(0, T[v]); a.ld_ro(0x45, 0x1B, ireg=0); a.movrr0(0x1A, 0x45)
        a.movrr0(0x39, 0x50); a.movrr0(0x3A, 0x50); a.movrr0(T1, 0x51); a.movrr(0x79, T1); a.movrr(0x7A, T1); a.sbw(2, 1)
        a.ld(0x46, 7)
        a.label(f"sc_f{tag}"); a.ldm(0x5D, 0x5D, ireg=1); a.orrr(0x5D, 0x1A); a.st_inc(0x5D, 2)
        a.sb(0x46, 1); a.jmp(f"sc_f{tag}", cc="NZ")
    # scratch bars: hand and cut word; spin bars: SPIN
    a.ldw(0, T["swi"]); a.ld_ro(0x44, G0, ireg=0); a.movrr0(T1, 0x44); a.movrr(0x45, T1)
    a.sb(0x45, SC.NONE); a.jmp("sc_spin", cc="NZ", neg=True)
    a.movrr0(0x1C, 0x44)
    a.ldw(0, T["hidx"]); a.movrr0(0x1B, 0x43); a.ld_ro(0x45, 0x1B, ireg=0); a.movrr0(IDX, 0x45); idx_ptr(a, T)
    a.ld0(XA, 32); a.cal("RBLIT")
    a.movrr(0x45, 0x1C); a.movrr0(0x1B, 0x45)
    a.ldw(0, T["swc"]); a.ld_ro(0x46, G0, ireg=0); a.movrr0(XA, 0x46)
    a.ldw(0, T["widx"]); a.ld_ro(0x45, 0x1B, ireg=0); a.movrr0(IDX, 0x45); idx_ptr(a, T); a.cal("RBLIT")
    a.rtn()
    a.label("sc_spin")
    a.ldw(0, T["sh"]); a.ld_ro(0x44, KAGE, ireg=0); a.movrr0(IDX, 0x44); idx_ptr(a, T); a.ld0(XA, 32); a.cal("RBLIT")
    a.rtn()


def emit_glint(a, T):
    a.label("GLINT")                                       # angle in bank-0 $1B
    for d0, t0 in ((0x14, "clo"), (0x15, "chi"), (0x16, "slo"), (0x17, "shi")):
        a.ldw(0, T[t0]); a.ld_ro(0x52, 0x1B, ireg=0); a.movrr0(d0, 0x52)
    for d1, t1 in ((0x54, "gxlo"), (0x55, "gxhi"), (0x56, "gylo"), (0x57, "gyhi")):
        a.ldw(0, T[t1]); a.ld_ro(d1, 0x1B, ireg=0)
    a.ld(0x46, 16)
    a.label("sc_g")
    a.addm(0x54, 0x14, 2); a.addm(0x56, 0x16, 2)
    a.movrr0(0x19, 0x57)
    a.ldw(0, T["rowlo"]); a.ld_ro(0x50, 0x19, ireg=0); a.movrr0(T1, 0x55); a.addrr(0x50, T1)
    a.ldw(0, T["rowhi"]); a.ld_ro(0x51, 0x19, ireg=0); a.ldw(0, T["nbit"]); a.ld_ro(0x45, 0x19, ireg=0)
    a.movrr0(0x1A, 0x45)
    a.movrr0(0x39, 0x50); a.movrr0(0x3A, 0x50); a.movrr0(T1, 0x51); a.movrr(0x79, T1); a.movrr(0x7A, T1); a.sbw(2, 1)
    a.ldm(0x5D, 0x5D, ireg=1); a.andrr(0x5D, 0x1A); a.st_inc(0x5D, 2)
    a.sb(0x46, 1); a.jmp("sc_g", cc="NZ")
    a.rtn()


def send(a, tag):
    for b in range(8):
        a.ld(0x40, 0x82 | (b >> 2) << 4); a.ld(0x41, 0); a.ld(0x42, b & 3); a.stlem(0x40, 0x42, CMD)
        a.movrr0(0x38, L1 if b & 1 else L0); a.ld(0x78, (BUF + 128 * b) >> 8)
        a.cal("BANDI" if tag == "SENDI" else "BAND")


CODE_END = 0x2800                          # code below, data above (to $4000)


def fader_tables(sc):
    out = {k: bytearray() for k in ("flo", "fhi", "flo2", "fhi2", "fv0", "fv1")}
    for i in range(13):
        b, v0, v1 = sc.fader[3 * i:3 * i + 3]
        for n, bb in (("", b), ("2", b + 1)):
            p = BUF + 128 * bb + 8 + SC.CX + 43
            out["flo" + n].append(p & 0xFF); out["fhi" + n].append(p >> 8)
        out["fv0"].append(v0); out["fv1"].append(v1)
    return out


PADK = 8                                   # inner delay loop count: one pad unit
PACE = os.path.join(HERE, "pace.bin")      # pad units per frame, [sub][beat] (written by pace())
TARGET = 68250                             # 75 ms at 910 kHz


def build(nframes, name="rom-euro", start=0, D=None, pad=None):
    D = D or Datas()
    if pad is None: pad = open(PACE, "rb").read() if os.path.exists(PACE) else bytes(6 * NB)
    free = G.usable()
    br, pu = D.br, D.pu
    # sprites: dancers 0-12, titles 16-19, key patches 32-59, rays 64-67, boxes 70-73, words 80-97
    # (address table: lo at +i, hi at +128+i)
    numbered = [(i, s) for i, s in enumerate(br.dancers)] + [(16 + i, s) for i, s in enumerate(br.titles)] + \
               [(32 + i, s) for i, s in enumerate(br.patches)] + [(64 + i, s) for i, s in enumerate(pu.rays)] + \
               [(70 + i, s) for i, s in enumerate(pu.boxes)] + [(80 + i, s) for i, s in enumerate(pu.words)]
    tg = D.tg
    numbered += [(100 + i, s) for i, s in enumerate(tg.bodies)] + [(104 + i, s) for i, s in enumerate(tg.arms)] + \
                [(130 + i, s) for i, s in enumerate(tg.sparkles)] + [(136 + i, s) for i, s in enumerate(tg.years)]
    sc = D.sc
    numbered += [(140 + i, sc.labels[57 * i:57 * i + 57]) for i in range(16)] + \
                [(160 + i, s) for i, s in enumerate(sc.hands)] + [(176 + i, s) for i, s in enumerate(sc.words)] + \
                [(186 + i, s) for i, s in enumerate(sc.spins)] + [(189, sc.arm)]
    top = max(i for i, _ in numbered) + 1
    adr = bytearray(128 + 128); sprlo, sprhi = bytearray(top), bytearray(top); blobs = []
    for i, spr in numbered:
        p = G.alloc(free, len(spr)); sprlo[i], sprhi[i] = p & 0xFF, p >> 8; blobs.append((p, spr))
        if i < 128: adr[i], adr[128 + i] = p & 0xFF, p >> 8
    mirror = bytearray(128 + PU.NPH)
    for k in range(PU.NPH):                                # phase -k's last chunk of band 0 (column 40)
        m = (PU.NPH - k) % PU.NPH
        p = (adr[128 + 64 + m] << 8 | adr[64 + m]) + 40
        mirror[k], mirror[128 + k] = p & 0xFF, p >> 8
    t, ages = br.t, AGEMAX + 1
    flags, scene = song(); strong, weak, kbar, sbar = env_tables()
    tt = tg.t; rlo, rhi, rbit = tg.rows
    tables = {"flags": flags[:NB], "scene": scene[:NB], "kind": bytes(KIND), "sprlo": sprlo, "sprhi": sprhi,
              "mirror": mirror, "bricks": tg.bricks, "deltas": tg.deltas, "col": tt["col"], "aq": tt["aq"],
              "spk": tt["spk"], "mhx": tt["mhx"], "mhy": tt["mhy"], "mnx": tt["mnx"], "mny": tt["mny"],
              "bh": bytes(100 + v for v in tt["bh"]), "bh8": bytes(104 + TG.NARM * v for v in tt["bh"]),
              "yv": bytes(136 + v for v in tt["yv"]), "nx": bytes(v & 255 for v in TG.NX),
              "ny": bytes(v & 255 for v in TG.NY), "rowlo": rlo, "rowhi": rhi, "rowbit": rbit,
              "deck": sc.deck, "ang": sc.t["ang"], "lidx": bytes(140 + (a >> 2) for a in range(SC.NA)),
              "clo": sc.trig[0], "chi": sc.trig[1], "slo": sc.trig[2], "shi": sc.trig[3],
              "gxlo": sc.trig[4], "gxhi": sc.trig[5], "gylo": sc.trig[6], "gyhi": sc.trig[7], "nbit": sc.nbit,
              "fy": sc.t["fy"], "swi": sc.t["wi"], "swc": sc.t["wc"], "widx": bytes(176 + i for i in range(9)),
              "hidx": bytes(160 + (((a + 24) >> 2) & 15) for a in range(SC.NA)), "sh": bytes(186 + v for v in sc.t["sh"]),
              **fader_tables(sc),
              "strong": strong, "weak": weak, "kbar": kbar, "sbar": sbar,
              "tv": bytes(v + 16 for v in t["tv"][:ages]), "bq": bytes(v + 70 for v in pu.t["bq"][:ages]),
              "pose": t["pose"][:BR.NFR], "dx": t["dx"][:BR.NFR], "tx": t["tx"][:BR.NFR],
              "w1": bytes(v + 32 if v != BR.NOKEY else v for v in t["w1"][:BR.NFR]),
              "w2": bytes(v + 32 if v != BR.NOKEY else v for v in t["w2"][:BR.NFR]),
              "bk": bytes(v + 32 for v in t["bk"][:BR.NFR]),
              "ph": pu.t["ph"][:PU.NFR], "wi": bytes(v + 80 for v in pu.t["wi"][:PU.NFR]), "kb": br.kb,
              "pad": pad, "padlo": bytes(6), "padhi": bytes(6)}
    a = Asm(N.CODE); emit(a, {k: 0 for k in tables}, nframes, start); size = len(a.assemble())
    free.append([N.CODE + size, 0x4000])                   # data fills the code area after the code
    T = {}
    for k, v in tables.items():
        T[k] = G.alloc(free, len(v)); blobs.append((T[k], bytes(v)))
    rows = [T["pad"] + s * NB - 1 for s in range(6)]
    for k, v in (("padlo", bytes(r & 255 for r in rows)), ("padhi", bytes(r >> 8 for r in rows))):
        blobs = [(p, v if p == T[k] else b) for p, b in blobs]
    a = Asm(N.CODE); emit(a, T, nframes, start); code = a.assemble()
    assert len(code) == size
    blobs.append((N.CODE, code))
    left = sum(hi - lo for lo, hi in free)
    return N.make_rom(blobs, name), a.labels, len(code), left


def measure(pad, start=0, n=None):
    """Cycles each frame takes (FRAME to FRAME) over the show, with pad table pad."""
    import subprocess
    n = n or NB * FPB
    dst, lab, size, left = build(n, "rom-euro1", start, pad=pad)
    env = dict(os.environ, BENCH_A=f"{lab['A']:04X}", BENCH_B=f"{lab['B']:04X}", BENCH_M=f"{lab['FRAME']:04X}")
    sc = "/tmp/claude-0/pace.txt"; open(sc, "w").write(f"wait 2500\npress AC\nwait {n * 80 + 1000}\n")
    out = subprocess.run([os.path.join(HERE, "..", "build", "fxbench"), "-d", dst, sc], capture_output=True,
                         text=True, env=env).stderr
    m = [int(l.split()[1]) for l in out.splitlines() if l.startswith("MARK")]
    return np.diff(m), left


def pace():
    """Measure every frame with no padding and with one unit everywhere, then write the pad table."""
    d0, _ = measure(bytes(6 * NB))
    d1, _ = measure(bytes([1]) * (6 * NB))
    unit = float(np.median(d1 - d0))
    pad = bytearray(6 * NB)
    for f, c in enumerate(d0):
        b, k = divmod(f, FPB)
        pad[(5 - k) * NB + b] = max(0, min(255, round((TARGET - c) / unit)))
    pad[(5 - (NB * FPB - 1) % FPB) * NB + NB - 1] = pad[(5 - (NB * FPB - 2) % FPB) * NB + NB - 1]
    open(PACE, "wb").write(pad)
    d, left = measure(bytes(pad))
    print(f"unpadded {d0.min()}-{d0.max()} cycles, unit {unit:.0f}; paced {d.min()}-{d.max()} "
          f"(target {TARGET}, {d.min() / 910:.1f}-{d.max() / 910:.1f} ms); ROM left {left}")


def test(cases=(1, 2, 7, 13, 50, 97, 200, 390, 600, 723), start=0):
    import drawkernel as DK
    D = Datas()
    ok = True
    for n in cases:
        dst, lab, size, left = build(n, "rom-euro1", start, D)
        shot = "/tmp/claude-0/euro1.pgm"
        cyc, _ = N.run(dst, lab, shot=shot, script=f"wait 2500\npress AC\nwait {1000 + n * 80}\n")
        got = np.array(DK.read_pgm(shot), np.uint8)
        want = twin(n, start, D)[:got.shape[0], :got.shape[1]]
        bad = int((got[:, :95] != want[:, :95]).sum())
        print(f"{n:4d} frames: {cyc / n:7.0f} cycles a frame, {bad} pixels differ")
        ok &= bad == 0
    print(f"code {size} bytes, ROM left {left}; all exact: {ok}")
    return ok


if __name__ == "__main__":
    if "rom" in sys.argv[1:]:                  # the show, looping forever, in out/demo
        dst, lab, size, left = build(0, "demo")
        print(f"{dst}/rom1.bin: code {size} bytes, ROM left {left}")
    elif "pace" in sys.argv[1:]: pace()
    elif "invert" in sys.argv[1:]: test((1, 2, 6, 7, 25, 30, 48, 61, 96, 150, 192), start=96)
    elif "scratch" in sys.argv[1:]: test((1, 2, 6, 25, 30, 33, 50, 61, 96), start=80)
    elif "tag" in sys.argv[1:]: test((1, 2, 3, 13, 20, 60, 100, 133, 140, 165, 192), start=0)
    elif "pump" in sys.argv[1:]: test((1, 2, 6, 13, 19, 40, 96), start=32)
    elif "break" in sys.argv[1:]: test((1, 2, 5, 6, 7, 20, 33, 61, 96, 150, 192), start=BR.START)
    else: test()
