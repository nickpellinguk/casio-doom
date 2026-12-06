#!/usr/bin/env python3
"""Native frame loop for the Euro demo (FX-7000G): the beat engine, the screen buffer and the LCD send
with horizontal shake and whole-screen invert.  A test scene (static stripes + kick and snare meters)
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
import euro as E
import native as N, ngame as G
from asm import Asm, CMD, DAT

FPB = E.FPB
BUF = 0x4000                               # 8 bands x 128
SCENES = [name for name, _ in E.SONG]
NB = sum(n for _, n in E.SONG)

# song flags (one byte a beat)
KICK, SNARE, ACCENT, BARINV, STRONG = 1, 2, 4, 8, 16

# bank-1 state
SUBC, CUR, ACCF, PAR, SHK, L0, L1, INVF, FR, KB, SB_ = 0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A
SCN, FRH = 0x6B, 0x6C
# bank-0 state
KAGE, SAGE, BEAT, T0, S0 = 0x20, 0x21, 0x22, 0x23, 0x24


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
            if name == "invert" and b % 8 >= 4: v |= BARINV
            if name in ("pump", "invert"): v |= STRONG
            flags[b], scene[b] = v, si
            b += 1
    return flags, scene


def env_tables():
    kick = [math.exp(-a / 3) if a < 12 else 0.0 for a in range(256)]
    snare = [math.exp(-a / 2.5) if a < 12 else 0.0 for a in range(256)]
    strong = bytes(round(2 * k) for k in kick)
    weak = bytes(round(1 * k) for k in kick)
    kbar = bytes(round(96 * k) for k in kick)
    sbar = bytes(round(96 * s) for s in snare)
    return strong, weak, kbar, sbar


def static_buffer():
    buf = bytearray(1024)
    for b in range(6):
        for c in range(96): buf[128 * b + 8 + c] = ((c * 7) ^ (b * 29) ^ (c >> 3)) & 0xFF
    return buf


# ------------------------------------------------------------------ Python twin of the native loop
def twin(nframes):
    """Screen (64 x 96, 1 = dark) after nframes frames."""
    flags, scene = song(); strong, weak, kbar, sbar = env_tables()
    buf = static_buffer()
    kage = sage = 254; beat = 0; sub = 0; par = 0; cur = 0
    for f in range(nframes):
        kage = (kage + 1) & 255; sage = (sage + 1) & 255
        acc = 0
        if sub == 0:
            sub = 6; cur = flags[beat]; beat += 1
            if cur & KICK: kage = 0
            if cur & SNARE: sage = 0
            if cur & ACCENT: acc = 1
        sub -= 1
        shk = (strong if cur & STRONG else weak)[kage]
        par ^= 1
        start = 8 + shk if par else 8 - shk
        inv = acc or (cur & BARINV) != 0
        # scene: meters
        for band, n in ((7, kbar[kage]), (6, sbar[sage])):
            for c in range(96): buf[128 * band + 8 + c] = 0xFF if c < n else 0
    scr = np.zeros((64, 96), np.uint8)
    for y in range(64):
        b, r = divmod(y, 8); bit = 3 - r if r < 4 else 11 - r
        for x in range(96):
            scr[y, x] = (buf[128 * b + start + x] >> bit) & 1
    return scr ^ (1 if inv else 0)


# ------------------------------------------------------------------ native code
def emit(a, T, nframes):
    a.label("START")
    a.pst("IE", 0); a.pst("IF", 0x01); a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)      # display on
    # buffer from the static image in ROM (BUP: (+IZ) <- (+IX) until IX == IY)
    for i in range(8): a.ld0(0x08 + i, 0xFF)                                          # invert mask
    a.ldw(2, BUF - 1)
    a.cal("COPYSTATIC")
    a.ld0(KAGE, 254); a.ld0(SAGE, 254); a.ld0(BEAT, 0); a.ld(SUBC, 0); a.ld(PAR, 0); a.ld(CUR, 0)
    a.ld(FR, nframes & 0xFF); a.ld(FRH, (nframes >> 8) + (1 if nframes & 0xFF else 0))
    a.label("A")
    a.label("FRAME")
    # ---- beat engine
    a.ad(KAGE, 1); a.ad(SAGE, 1); a.ld(ACCF, 0)
    a.an(SUBC, 0xFF); a.jmp("nobeat", cc="NZ")
    a.ld(SUBC, 6)
    a.ldw(0, T["flags"]); a.ld_ro(CUR, BEAT, ireg=0)
    a.ldw(0, T["scene"]); a.ld_ro(SCN, BEAT, ireg=0)
    a.ad(BEAT, 1)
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
    a.bit_i(CUR, BARINV); a.jmp("nobi", cc="NZ"); a.ld(INVF, 1); a.label("nobi")
    # ---- scene (test: kick and snare meters in bands 7 and 6)
    a.ldw(0, T["kbar"]); a.ld_ro(KB, KAGE, ireg=0)
    a.ldw(0, T["sbar"]); a.ld_ro(SB_, SAGE, ireg=0)
    for band, n in ((7, KB), (6, SB_)):
        a.ldw(2, BUF + 128 * band + 7); a.ld(0x57, 96); a.movrr0(T0, n); a.movrr(0x56, T0)
        a.cal("METER")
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
    a.label("COPYSTATIC")                                  # 1024 bytes, 8 at a time
    a.ldw(0, T["static"]); a.ld(0x57, 128)
    a.label("cs"); a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.sb(0x57, 1); a.jmp("cs", cc="NZ")
    a.rtn()
    a.label("METER")                                       # IZ = row - 1, $56 = lit columns, $57 = 96
    a.label("m1"); a.an(0x56, 0xFF); a.jmp("m2", cc="NZ", neg=True)
    a.ld(0x5E, 0xFF); a.st_inc(0x5E, 2); a.sb(0x56, 1); a.sb(0x57, 1); a.jmp("m1")
    a.label("m2"); a.ld(0x5E, 0)
    a.label("m3"); a.an(0x57, 0xFF); a.jmp("m4", cc="NZ", neg=True)
    a.st_inc(0x5E, 2); a.sb(0x57, 1); a.jmp("m3")
    a.label("m4"); a.rtn()
    for name, inv in (("BAND", False), ("BANDI", True)):
        a.label(name)
        for _ in range(12):
            a.ldm(0x48, 0x4F, ireg=0)
            if inv: a.xrm(0x48, 0x08)
            a.stlem(0x48, 0x4F, DAT)
        a.rtn()


def send(a, tag):
    for b in range(8):
        a.ld(0x40, 0x82 | (b >> 2) << 4); a.ld(0x41, 0); a.ld(0x42, b & 3); a.stlem(0x40, 0x42, CMD)
        a.movrr0(0x38, L1 if b & 1 else L0); a.ld(0x78, (BUF + 128 * b) >> 8)
        a.cal("BANDI" if tag == "SENDI" else "BAND")


def build(nframes, name="rom-euro"):
    free = G.usable()
    T = {k: G.pages(free, 1) for k in ("flags", "scene", "strong", "weak", "kbar", "sbar")}
    T["static"] = G.pages(free, 4)
    a = Asm(N.CODE); emit(a, T, nframes); code = a.assemble()
    flags, scene = song(); strong, weak, kbar, sbar = env_tables()
    blobs = [(N.CODE, code), (T["flags"], bytes(flags)), (T["scene"], bytes(scene)), (T["strong"], strong),
             (T["weak"], weak), (T["kbar"], kbar), (T["sbar"], sbar), (T["static"], bytes(static_buffer()))]
    return N.make_rom(blobs, name), a.labels, len(code)


def test(cases=(1, 2, 7, 13, 50, 97, 200, 390, 600, 723)):
    import drawkernel as D
    ok = True
    for n in cases:
        dst, lab, size = build(n, "rom-euro1")
        shot = "/tmp/claude-0/euro1.pgm"
        cyc, _ = N.run(dst, lab, shot=shot, script=f"wait 2500\npress AC\nwait {1000 + n * 40}\n")
        got = np.array(D.read_pgm(shot), np.uint8)
        want = twin(n)[:got.shape[0], :got.shape[1]]
        bad = int((got[:, :95] != want[:, :95]).sum())
        print(f"{n:4d} frames: {cyc / n:7.0f} cycles a frame, {bad} pixels differ")
        ok &= bad == 0
    print(f"code {size} bytes; all exact: {ok}")
    return ok


if __name__ == "__main__":
    test()
