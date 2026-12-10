#!/usr/bin/env python3
"""Native playback of the Casiopunk drive, from external ROM.

Per frame, per band:
  1. copy 96 bytes of the 128-column city band into a RAM buffer, starting at the frame's pan
     plus the band's tear: panning is just a different start address;
  2. XOR in this frame's runs (the gags, relative to that window);
  3. lay the cockpit over it, AND mask then OR ink, from a pose's band row at the sway + tear start;
  4. on the title frames, lay the (torn) title over bands 0-3 the same way;
  5. stream the buffer to the LCD.

The delta stream, per frame, per band: 6 header bytes (city, cockpit mask, title mask addresses;
title hi 0 = no title), a run count, then per run: start column (as BUF + c), length, XOR bytes.
Ink rows sit INK above their masks.

    python3 player.py          build out/rom-casiopunk and check frames against the model
    python3 player.py gif      ... and record casiopunk.gif on the emulator
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, os.pardir, os.pardir, "tools")]
import numpy as np
from asm import Asm, CMD, DAT
import logkernel as Kn, drawkernel as D, extrom as X
import city as C, cockpit as K, scene as S

ROOT = Kn.ROOT
HOOK, CODE = Kn.HOOK, 0x8000
CITY = 0x0000                     # 4 frames x 8 bands x 128 bytes
MASK, INK = 0x1000, 0x1000        # overlay masks from MASK; each ink row at mask + INK
RC = 12                           # cockpit rows padded RC columns each side (sway + tear)
CKW = 96 + 2*(RC + K.PAD)         # 124 -> stride 128
RT = 24                           # title rows padded RT each side (it tears twice as far)
TTW = 96 + 2*RT                   # 144
TTL = MASK + 3*8*128              # the title's 4 band rows, after the cockpit's 24
FTL, FTH, DLY = 0x3600, 0x3700, 0x3800
HK = 0x8400                       # the end card's 4 band rows (bands 2-5), ink at + INK
ZERO = 0x2000 + (TTL - MASK) + 4*TTW  # == CLEAR + INK; 96 zero bytes: 'no cockpit ink' once the title has it
CLEAR = TTL + 4*TTW               # 128 x $FF: a black city band, and (ink at + INK = ZERO) a see-through cockpit
DELTA = [(CLEAR + 128, 0x2000), (ZERO + 128, FTL),
         (HK + 4*96, HK + INK), (HK + INK + 4*96, 0x9FD0), (0xA0A0, 0xB120), (0xB140, 0xC000)]
BUF = 0x4100
HPAGE = 0xA1                      # the melt's 16 rows of 96, one at the start of each page $A1..$B0
MELT0 = 140                       # first melt frame
FPS = 11.5                        # steady: the slowest frame (driving through the hologram) fits


def bit(w): return (0x8 >> (w % 4)) << (4*(w // 4))


def bands(img):
    a = np.asarray(img).reshape(8, 8, -1)
    out = np.zeros((8, a.shape[2]), np.uint8)
    for w in range(8): out |= a[:, w, :].astype(np.uint8) * bit(w)
    return out


def overlay_rows(layer, pad):
    """A layer (-1/0/1) padded `pad` columns each side by repeating its edges -> (mask, ink) bands."""
    L = np.pad(layer, ((0, 0), (pad, pad)), mode="edge")
    return ~bands((L >= 0).astype(int)) & 0xFF, bands((L == 1).astype(int))


def encode(d):
    """A band's XOR bytes -> run count, then (BUF + c, len, bytes) per run."""
    runs, c = [], 0
    while c < 96:
        if d[c]:
            e = c
            while e < 96 and (d[e] or (e + 2 < 96 and d[e + 1] and d[e + 2])): e += 1
            runs.append((c, d[c:e])); c = e
        else: c += 1
    out = bytearray([len(runs)])
    for c, r in runs: out += bytes([(BUF & 0xFF) + c, len(r)]) + bytes(r)
    return bytes(out)


def tables():
    S.preload()
    st = S.frames()
    city = [bands(S._BG[f]) for f in range(4)]
    ov = bytearray(b"\xff" * 0x1000 * 2)     # masks at MASK, inks at MASK + INK (relative to MASK)
    ck = {}
    for p in range(3):
        m, k = overlay_rows(K.LAYERS[p], RC)
        assert m.shape[1] == CKW
        for b in range(8):
            a = (p*8 + b)*128
            ov[a:a + CKW] = bytes(m[b]); ov[INK + a:INK + a + CKW] = bytes(k[b])
            ck[p, b] = MASK + a
    t = S.title_layer(); assert (t[32:] < 0).all()
    m, k = overlay_rows(t, RT)
    tt = {}
    for b in range(4):
        a = TTL - MASK + b*TTW
        ov[a:a + TTW] = bytes(m[b]); ov[INK + a:INK + a + TTW] = bytes(k[b])
        tt[b] = TTL + b*TTW
    hk = {}
    h = S.hacked_layer(); assert (h[:16] < 0).all() and (h[48:] < 0).all()
    m, k = overlay_rows(h, 0)
    ov_hk = [(HK, b"".join(bytes(m[b]) for b in range(2, 6))), (HK + INK, b"".join(bytes(k[b]) for b in range(2, 6)))]
    for b in range(2, 6): hk[b] = HK + (b - 2)*96
    ov_used = ov_hk + [(MASK, bytes(ov[:TTL - MASK + 4*TTW])), (MASK + INK, bytes(ov[INK:INK + TTL - MASK + 4*TTW]))]

    want = [S.compose(s) for s in st]
    m0 = next(n for n, s in enumerate(st) if s.get("melt") is not None)
    assert m0 == MELT0 and all(s.get("melt") is not None for s in st[m0:])
    F = bands(want[m0 - 1]).astype(int)               # the picture that melts
    Fp = np.vstack([np.full((1, 96), 0xFF), F])       # F[-1]: black
    hrows = []                                        # row i = 2b+1-q: the band b byte at q 4-row steps down
    for i in range(16):
                                                      # i odd: F[(i-1)/2]; i even: F[i/2] << 4 | F[i/2 - 1] >> 4
        if i % 2: hrows.append(bytes(F[(i - 1)//2].astype(np.uint8)))
        else: hrows.append(bytes((((F[i//2] << 4) | (Fp[i//2] >> 4)) & 0xFF).astype(np.uint8)))
    chunks = []
    for n, s in enumerate(st[:m0]):
        stream = bytearray()
        for b in range(8):
            rows = slice(8*b, 8*b + 8)
            off = s["pan"] + s["tear"][b]
            assert -C.MARGIN <= off <= C.MARGIN, (n, b, off)
            base = S._BG[s["bg"]][rows][:, C.MARGIN + off:C.MARGIN + off + 96]
            pre = np.where(s["layer"][rows] >= 0, s["layer"][rows], base)
            j = K.PAD - s["sway"] + s["tear"][b]
            ckl = K.LAYERS[s["pose"]][rows][:, np.clip(np.arange(96) + j, 0, K.W - 1)]
            vis = ckl < 0
            if s["title"] and b < 4:
                tl = S.title_layer()[rows][:, np.clip(np.arange(96) - 2*s["tear"][b], 0, 95)]
                vis &= tl < 0
            if s["hacked"] and 2 <= b < 6:
                vis &= S.hacked_layer()[rows] < 0
            d = bands(np.vstack([np.zeros((8*b, 96), int), (pre ^ base) & vis, np.zeros((56 - 8*b, 96), int)]))[b]
            ca = CITY + (s["bg"]*8 + b)*128 + C.MARGIN + off
            cm = ck[s["pose"], b] + RC + j
            ta = tt[b] + RT - 2*s["tear"][b] if s["title"] and b < 4 else hk[b] if s["hacked"] and 2 <= b < 6 else 0
            stream += bytes([ca & 0xFF, ca >> 8, cm & 0xFF, cm >> 8, ta & 0xFF, ta >> 8])
            stream += encode(d)
        chunks.append(bytes(stream))
    for q in S.melt.steps: chunks.append(bytes(q))    # melt frames: their 48 step counts
    regions = [list(r) for r in DELTA]; placed = []; ftl, fth = bytearray(), bytearray()
    regions = [r for r in regions if r[0] != 0xA0A0]
    regions += [[0x3900, 0x4000], [0xA0A0, HPAGE*256]]        # blank firmware ROM; around the melt rows:
    regions += [[(HPAGE + i)*256 + 96, (HPAGE + i + 1)*256 if i < 15 else 0xB120] for i in range(16)]
    order = sorted(range(len(chunks)), key=lambda i: -len(chunks[i]))   # biggest first, into the tightest gap
    at = {}
    for i in order:
        r = min((r for r in regions if r[1] - r[0] >= len(chunks[i])), key=lambda r: r[1] - r[0])
        at[i] = r[0]; r[0] += len(chunks[i])
    chunks = [(at[i], ch) for i, ch in enumerate(chunks)]
    for adr, ch in chunks:
        placed.append((adr, ch)); ftl.append(adr & 0xFF); fth.append(adr >> 8)
    cityb = b"".join(bytes(city[f][b]) for f in range(4) for b in range(8))
    hr = [((HPAGE + i)*256, hrows[i]) for i in range(16)]
    return want, dict(city=cityb, ov=ov_used + hr, deltas=placed, ftl=bytes(ftl), fth=bytes(fth))


def emit(a, nfr, stop_after=None, delays=None):
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ld0(0x10, 0)
    if stop_after is not None: a.ld(0x6E, stop_after & 0xFF); a.ld(0x6D, stop_after >> 8)
    a.label("frame"); a.label("A")
    a.ldw(1, FTL); a.ld_ro(0x50, 0x10, ireg=1); a.ldw(1, FTH); a.ld_ro(0x51, 0x10, ireg=1)
    a.movrr0(0x38, 0x50); a.movrr0(0x1E, 0x51); a.movrr(0x78, 0x1E)  # I0 = this frame's stream
    a.ld0(0x19, 0)
    a.movrr(0x57, 0x10); a.sb(0x57, MELT0); a.jmp("melt", cc="C", neg=True)
    a.label("band")
    nb, b1 = Kn.L("nb"), Kn.L("b1")
    a.movrr(0x57, 0x19); a.an(0x57, 0x03); a.jmp(nb, cc="NZ")
    a.movrr(0x57, 0x19); a.an(0x57, 0x04); a.jmp(b1, cc="NZ")
    D.gfx_cmd(a, 0); a.jmp(nb)
    a.label(b1); D.gfx_cmd(a, 1)
    a.label(nb)
    a.ldm(0x50, 0x55, ireg=0)                                       # city, cockpit, title addresses
    # city window -> BUF
    a.movrr0(0x39, 0x50); a.movrr0(0x1E, 0x51); a.movrr(0x79, 0x1E)
    # ... ANDed with the cockpit mask on the way (I0 parked: it's the store pointer)
    a.movrr(0x5E, 0x38); a.movrr0(0x1E, 0x78); a.movrr(0x5F, 0x1E)
    a.movrr0(0x3A, 0x52); a.movrr0(0x1E, 0x53); a.movrr(0x7A, 0x1E)
    a.ldw(0, BUF); a.ld(0x47, 12)
    a.label("cp"); a.ldm(0x48, 0x4F, ireg=1); a.ldm(0x00, 0x07, ireg=2, bank1=False); a.andm(0x48, 0x00)
    a.stm(0x48, 0x4F, ireg=0); a.sb(0x47, 1); a.jmp("cp", cc="NZ")
    a.movrr0(0x38, 0x5E); a.movrr0(0x1E, 0x5F); a.movrr(0x78, 0x1E)
    # runs
    a.ldm(0x46, 0x46, ireg=0); a.an(0x46, 0xFF); a.jmp("ovl", cc="NZ", neg=True)
    a.label("run")
    a.ldm(0x45, 0x45, ireg=0); a.ldm(0x44, 0x44, ireg=0)
    a.movrr0(0x3A, 0x45); a.movrr0(0x12, 0x45); a.ad(0x12, 1); a.movrr(0x57, 0x12); a.movrr0(0x39, 0x57)
    a.ld(0x79, BUF >> 8); a.ld(0x7A, BUF >> 8)
    a.label("xb")
    a.ldm(0x48, 0x48, ireg=0); a.ldm(0x49, 0x49, ireg=1)
    a.movrr0(0x20, 0x48); a.xorrr(0x49, 0x20); a.stm(0x49, 0x49, ireg=2)
    a.sb(0x44, 1); a.jmp("xb", cc="NZ")
    a.sb(0x46, 1); a.jmp("run", cc="NZ")
    # the title: AND mask, OR ink, in place (I0 parked again)
    a.label("ovl")
    a.an(0x55, 0xFF); a.jmp("nt", cc="NZ", neg=True)
    a.movrr(0x5E, 0x38); a.movrr0(0x1E, 0x78); a.movrr(0x5F, 0x1E)
    for op, ink, lo, hi in (("cor", True, 0x52, 0x53), ("tand", False, 0x54, 0x55), ("tor", True, 0x54, 0x55)):
        a.movrr0(0x3A, lo); a.movrr0(0x1E, hi)
        if ink: a.ad(0x1E, INK >> 8)
        a.movrr(0x7A, 0x1E)
        a.ldw(1, BUF + 1); a.ldw(0, BUF); a.ld(0x47, 12)
        a.label(op)
        a.ldm(0x48, 0x4F, ireg=1); a.ldm(0x00, 0x07, ireg=2, bank1=False)
        (a.orm if ink else a.andm)(0x48, 0x00)
        a.stm(0x48, 0x4F, ireg=0); a.sb(0x47, 1); a.jmp(op, cc="NZ")
    a.movrr0(0x38, 0x5E); a.movrr0(0x1E, 0x5F); a.movrr(0x78, 0x1E)
    a.ld(0x52, (ZERO - INK) & 0xFF); a.ld(0x53, (ZERO - INK) >> 8)   # cockpit ink done: send ORs zeros
    a.label("nt")
    # BUF -> LCD
    # BUF | cockpit ink -> LCD
    a.movrr0(0x3A, 0x52); a.movrr0(0x1E, 0x53); a.ad(0x1E, INK >> 8); a.movrr(0x7A, 0x1E)
    a.ldw(1, BUF + 1); a.ld(0x47, 12)
    a.label("sd"); a.ldm(0x48, 0x4F, ireg=1); a.ldm(0x00, 0x07, ireg=2, bank1=False); a.orm(0x48, 0x00)
    a.stlem(0x48, 0x4F, DAT); a.sb(0x47, 1); a.jmp("sd", cc="NZ")
    a.ad(0x19, 1); a.movrr(0x57, 0x19); a.an(0x57, 0x08); a.jmp("band", cc="NZ", neg=True)
    a.label("B")
    a.label("paced")
    if stop_after is not None:
        a.sb(0x6E, 1); a.jmp("go", cc="C", neg=True); a.sb(0x6D, 1); a.jmp("halt", cc="C")
        a.label("go")
    if delays is not None:
        a.ldw(1, DLY); a.ld_ro(0x50, 0x10, ireg=1); a.an(0x50, 0xFF); a.jmp("nod", cc="NZ", neg=True)
        a.label("dl"); a.ld(0x51, 16); a.label("di"); a.sb(0x51, 1); a.jmp("di", cc="NZ")
        a.sb(0x50, 1); a.jmp("dl", cc="NZ")
        a.label("nod")
    a.ad(0x10, 1); a.movrr(0x57, 0x10); a.sb(0x57, nfr); a.jmp("frame", cc="NZ")
    a.ld0(0x10, 0); a.jmp("frame")
    a.label("halt"); a.jmp("halt")
    # the melt: band b, column pair p, q = steps[p] -> row 2b+1-q of the melt table, page HPAGE + row
    # (black if < 0). Four pairs (8 columns) a pass: steps by ldm, bytes by ldm_ro, one LCD write.
    a.label("melt")
    a.ld0(0x15, 1); a.ld0(0x3A, 0)
    a.label("mband")
    nb, b1 = Kn.L("mnb"), Kn.L("mb1")
    a.movrr(0x57, 0x19); a.an(0x57, 0x03); a.jmp(nb, cc="NZ")
    a.movrr(0x57, 0x19); a.an(0x57, 0x04); a.jmp(b1, cc="NZ")
    D.gfx_cmd(a, 0); a.jmp(nb)
    a.label(b1); D.gfx_cmd(a, 1)
    a.label(nb)
    a.movrr0(0x38, 0x50); a.movrr0(0x1E, 0x51); a.movrr(0x78, 0x1E)    # I0 = this frame's steps
    for j in range(4): a.ld0(0x20 + 2*j, 2*j)
    a.ld(0x47, 12)
    a.label("mg")
    a.ldm(0x58, 0x5B, ireg=0)
    for j in range(4):
        blk, out = Kn.L("mk"), Kn.L("mo")
        a.movrr0(0x17, 0x58 + j); a.movrr(0x5C, 0x15); a.subrr(0x5C, 0x17); a.jmp(blk, cc="C")
        a.movrr0(0x18, 0x5C); a.ad(0x18, HPAGE); a.movrr(0x7A, 0x18)
        a.ldm_ro(0x48 + 2*j, 0x20 + 2*j, 2, ireg=2); a.jmp(out)
        a.label(blk); a.ld(0x48 + 2*j, 0xFF); a.ld(0x49 + 2*j, 0xFF)
        a.label(out); a.ad(0x20 + 2*j, 8)
    a.stlem(0x48, 0x4F, DAT)
    a.sb(0x47, 1); a.jmp("mg", cc="NZ")
    a.ad(0x15, 2); a.ad(0x19, 1); a.movrr(0x57, 0x19); a.an(0x57, 0x08); a.jmp("mband", cc="NZ", neg=True)
    a.jmp("B")


_T = None


def build(stop_after=None, name="rom-casiopunk", delays=None):
    global _T
    if _T is None: _T = tables()
    want, tb = _T
    if delays is None: delays = pace(len(want))
    a = Asm(CODE)
    emit(a, len(want), stop_after, delays)
    code = a.assemble()
    assert len(code) <= 0x400, len(code)
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    X.wipe(rom1)
    X.place(rom1, [(CODE, code), (CITY, tb["city"]), (FTL, tb["ftl"]), (FTH, tb["fth"]),
                   (DLY, bytes(delays)), (ZERO, bytes(128)), (CLEAR, b"\xff"*128)] + tb["ov"] + tb["deltas"])
    rom1[HOOK:HOOK+3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, want, len(code), sum(len(c) for _, c in tb["deltas"])


def bench(dst, labels, script, mark=False):
    sc = os.path.join(ROOT, "out", "casiopunk.txt"); open(sc, "w").write(script)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    if mark: env["BENCH_M"] = f"{labels['A']:04X}"
    return subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr


def marks(n, delays):
    labels, dst, *_ = build(name="rom-casiopunk-test", delays=delays)
    out = bench(dst, labels, f"wait 2500\npress AC\nwait {n*120 + 500}\n", mark=True)
    m = [int(l.split()[1]) for l in out.splitlines() if l.startswith("MARK")]
    return [b - a for a, b in zip(m, m[1:])][:n]


def pace(n):
    p = os.path.join(HERE, "delays.bin")
    if os.path.exists(p) and len(open(p, "rb").read()) == n: return list(open(p, "rb").read())
    d0 = marks(n, [0]*n); d1 = marks(n, [100]*n)
    step = (sum(d1) - sum(d0))/(100*n)
    T = 910000/FPS
    print("unpaced cycles", min(d0), max(d0), "target", round(T))
    dl = [max(0, min(255, round((T - c)/step))) for c in d0]
    open(p, "wb").write(bytes(dl))
    return dl


def run(nframes):
    labels, dst, want, cs, ns = build(stop_after=nframes, name="rom-casiopunk-test")
    shot = os.path.join(ROOT, "out", "casiopunk.pgm")
    out = bench(dst, labels, f"wait 2500\npress AC\nwait 200\nwait {1000 + nframes*90}\nscale 1\nshot {shot}\n")
    cyc = [int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")]
    return cyc, D.read_pgm(shot), want, cs, ns


def record_gif(path=os.path.join(HERE, "casiopunk.gif"), ms=80):
    from PIL import Image
    labels, dst, want, *_ = build()
    rec = os.path.join(ROOT, "out", "casiopunk-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    bench(dst, labels, f"wait 2500\npress AC\nscale 3\nwait 200\nrecord {rec} 20\nwait {round(len(want)*2*1000/FPS)}\nrecord off\n")
    fr = [Image.open(os.path.join(rec, f)).convert("L") for f in sorted(os.listdir(rec))]
    w0 = np.asarray(want[0]).astype(bool)
    k = next(i for i, f in enumerate(fr) if ((np.asarray(f)[1::3, 1::3] < 128) == w0).all())
    fr = fr[k::ms // 20][:round(len(want)*1000/FPS/ms)]
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=ms, loop=0)
    return len(fr)


if __name__ == "__main__":
    ok = True
    for n in (0, 22, 28, 40, 60, 64, 66, 69, 80, 86, 95, 108, 111, 118, 125, 133, 139, 140, 141, 143, 145, 149, 152, 157):
        cyc, got, want, cs, ns = run(n)
        diff = int((np.array(got) != np.asarray(want[n % len(want)])).sum())
        ok &= diff == 0
        print(f"frame {n:3d}: pixel diffs {diff}   cycles {cyc[-1] if cyc else None}")
    print(f"code {cs} bytes, delta stream {ns} bytes, {len(want)} frames; all exact: {ok}")
    build()
    if "gif" in sys.argv[1:]: print("gif frames:", record_gif())
