#!/usr/bin/env python3
"""Native VQ player with byte-aligned block indices (vqplay.py's layout and block order otherwise).

One byte stream, read through IY:
  block index   rank r (most frequent first): r < 254 is one byte b, the entry at (b & 3) * 256 +
                (b & $FC); 254-509 is $FE, r - 254 (pages 4-7); 510-511 is $FF, $FE / $FF
  skip, count   canonical Huffman bits, as in vqplay.py; when the bit reader runs dry it takes the
                next byte of the same stream, so bit bytes sit between index bytes where needed
  frame base    one Huffman-stream bit before each frame's block list
The codebook is 512 entries of 4 bytes (one per LCD column, the nibble doubled), 64 to a page.
Runs that start on rows 0-3 are drawn two blocks at a time, both nibbles at once, with no read back.

    python3 examples/rickroll/vqbyte.py out/shots/vq4-k512-to10-step1.pkl [--fps 12.5]
"""
import argparse, collections, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import vqplay as P
from vqplay import Asm, CMD, DAT, D, XR, ROOT, HOOK, CODE, FB, ST, PERM, spans, Code, lcd_nibbles, model, calz, getbit, emit_decode
from vqplay import BIT, V, T, PL, PH, NF, SHL, SHH, CNT, STOPL, STOPH, B0, V0, K2, S2

PA, PB = 0x0000, 0x0400                       # codebook planes: ranks 0-255, 256-511
TABS = 0x0800                                 # skip symbols, count symbols, shot lengths, frame delays, packed
DLO, DHI, D1, D2 = 0x68, 0x69, 0x6A, 0x6B

R = 0x01                                      # bank 0: the index byte (plane offset)


def build_stream(Dk):
    cb = Dk["cb"]; empty = ~cb.any(1)
    shots = []
    for r in Dk["rec"]:
        if r[0] == "S": a = r[3][PERM]; shots.append((a, spans(~empty[a]), []))
        else: _, n, ci, x, fa, ch = r; shots[-1][2].append((ci, fa[PERM], spans(ch[PERM])))
    lists = [(a, sp) for a, sp, fr in shots] + [(fa, sp) for _, _, fr in shots for _, fa, sp in fr]
    freq = collections.Counter(int(idx[f + k]) for idx, sp in lists for _, f, c in sp for k in range(c))
    order = [s for s, _ in freq.most_common()]; rank = {s: i for i, s in enumerate(order)}
    CS = Code(collections.Counter(s for _, sp in lists for s, _, _ in sp))
    CC = Code(collections.Counter(c for _, sp in lists for _, _, c in sp))
    out = bytearray(); st = {"slot": 0, "used": 8}; nbit = [0]
    def bit(b):
        if st["used"] == 8: st["slot"] = len(out); out.append(0); st["used"] = 0
        out[st["slot"]] |= b << (7 - st["used"]); st["used"] += 1; nbit[0] += 1
    def code(cl):
        c, l = cl
        for i in range(l): bit((c >> (l - 1 - i)) & 1)
    def index(s):
        r = rank[s]
        if r < 254: out.append(r)
        elif r < 510: out.extend((0xFE, r - 254))
        else: out.extend((0xFF, r - 510 + 0xFE))
    def blist(idx, sp):
        for s, f, c in sp:
            code(CS.c[s]); code(CC.c[c])
            for k in range(c): index(int(idx[f + k]))
    for a, sp, fr in shots:
        blist(a, sp)
        for ci, fa, sp2 in fr: bit(ci); blist(fa, sp2)
    nidx = sum(c for _, sp in lists for _, _, c in sp)
    return shots, order, CS, CC, bytes(out), dict(indices=nidx, bitbytes=(nbit[0] + 7) // 8)


def emit(CS, CC, lay, stop_after=None, delay=None):
    SYMS, SYMC, SHOTS, DTAB, STREAM0, JUMPS = lay
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    for k in range(4):
        a.ld(0x54 + k, 0xF0); a.ld(0x5C + k, 0x0F)                   # keep masks (bank 1): low / high nibble
        a.ld0(0x14 + k, 0x0F); a.ld0(0x1C + k, 0xF0)                 # set masks (bank 0)
    a.ld0(K2, 2); a.ld0(K2 + 1, 0); a.ld0(S2 + 1, 0)
    if stop_after is not None: a.ld(STOPL, stop_after & 0xFF); a.ld(STOPH, stop_after >> 8)
    a.label("restart")
    a.ldw(1, STREAM0); a.ld(BIT, 0)
    a.ld(DLO, DTAB & 0xFF); a.ld(DHI, DTAB >> 8)
    a.ld(SHL, SHOTS & 0xFF); a.ld(SHH, SHOTS >> 8)

    a.label("shot")
    a.movrr0(0x38, SHL); a.movrr0(B0, SHH); a.movrr(0x78, B0)
    a.ldm(NF, NF, ireg=0, bank1=True); a.sb(SHL, 0xFF)
    a.an(NF, 0xFF); a.jmp("restart", cc="NZ", neg=True)
    a.ldw(2, ST - 1); a.ldm_fill(0x48, 0x4F, 0); a.ld(T, 96)
    a.label("clr"); a.stm(0x48, 0x4F, ireg=2, bank1=True); a.sb(T, 1); a.jmp("clr", cc="NZ")
    a.ld(PL, ST & 0xFF); a.ld(PH, ST >> 8); a.cal("blist")

    a.label("frame")
    a.label("A")
    getbit(a); a.jmp("keep", cc="C")
    a.ldw(0, ST); a.ldw(2, FB - 1); a.ld(T, 96)
    a.label("cpy"); a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.stm(0x48, 0x4F, ireg=2, bank1=True)
    a.sb(T, 1); a.jmp("cpy", cc="NZ")
    a.label("keep")
    a.ld(PL, FB & 0xFF); a.ld(PH, FB >> 8); a.cal("blist")
    a.ldw(0, FB)
    for half in (0, 1):
        D.gfx_cmd(a, half); a.ld(T, 48)
        a.label(f"lcd{half}"); a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.stlem(0x48, 0x4F, DAT)
        a.sb(T, 1); a.jmp(f"lcd{half}", cc="NZ")
    a.label("B")
    if delay:                                                        # this frame's padding: 257 x hi + lo turns of 20 cycles
        a.movrr0(0x38, DLO); a.movrr0(B0, DHI); a.movrr(0x78, B0)
        a.ldm(D1, D2, ireg=0, bank1=True); a.sb(DLO, 0xFE); a.jmp("dn", cc="C"); a.sb(DHI, 0xFF)
        a.label("dn")
        a.label("dl"); a.sb(D2, 1); a.jmp("dl", cc="C", neg=True)
        a.sb(D1, 1); a.jmp("dl", cc="C", neg=True)
    a.label("E")
    if stop_after is not None:
        a.sb(STOPL, 1); a.jmp("go", cc="C", neg=True); a.sb(STOPH, 1); a.jmp("halt", cc="C")
        a.label("go")
    a.sb(NF, 1); a.jmp("frame", cc="NZ"); a.jmp("shot")
    a.label("halt"); a.jmp("halt")

    a.label("blist")
    a.cal("dskip")
    a.movrr0(S2, V); a.addm(PL, S2, 2); a.addm(PL, S2, 2)            # P += 2 * skip
    a.cal("dcnt"); a.an(V, 0xFF); a.jmp("bdone", cc="NZ", neg=True)
    a.movrr0(B0, V); a.movrr(CNT, B0)
    a.movrr0(0x3A, PL); a.an0(0x3A, 0xFC); a.movrr0(B0, PH); a.movrr(0x7A, B0)   # IZ = block P's 4 bytes
    a.movrr0(S2, V); a.movrr0(B0, PL); a.movrr(T, B0)
    a.addm(PL, S2, 2); a.addm(PL, S2, 2)                             # P += 2 * count
    a.bit_i(T, 2); a.jmp("decL", cc="NZ")
    a.jmp("decH")

    def fetch(a, dst, bank1, tag):
        """next index -> 4 codebook bytes in dst..dst+3. A byte b < $FE is the entry at
        (b & 3) * 256 + (b & $FC); $FE b' is the same in pages 4-7; $FF b' (b' = $FE, $FF) in pages 0-3."""
        a.ldm(0x38, 0x38, ireg=1, bank1=False)
        a.movrr(T, 0x39); a.an(T, 0xFF); calz(a, "hop")
        a.bit_i(0x38, 0xFE); a.jmp("e" + tag, cc="NZ", neg=True)
        a.movrr(T, 0x38)
        a.label("p" + tag)
        a.an(T, 3); a.an0(0x38, 0xFC); a.movrr0(B0, T); a.movrr(0x78, B0)
        a.label("g" + tag)
        a.ldm(dst, dst + 3, ireg=0, bank1=bank1)
        ESC.append((tag, ))
    ESC = []
    def escapes(a):
        for (tag,) in ESC:
            a.label("e" + tag)
            a.movrr(0x58, 0x38)                                      # $FE: +4 pages, $FF: +0
            a.ldm(0x38, 0x38, ireg=1, bank1=False)
            a.movrr(T, 0x39); a.an(T, 0xFF); calz(a, "hop")
            a.movrr(T, 0x38); a.bit_i(0x58, 1); a.jmp("p" + tag, cc="NZ", neg=True)
            a.an(T, 3); a.sb(T, 0xFC); a.an0(0x38, 0xFC); a.movrr0(B0, T); a.movrr(0x78, B0)
            a.jmp("g" + tag)

    a.label("decL")                                                  # rows 0-3: a pair if 2+ blocks are left
    a.sb(CNT, 2); a.jmp("oneL", cc="C")
    fetch(a, 0x4C, True, "a"); fetch(a, 0x0C, False, "b")
    a.andm(0x4C, 0x14, 4); a.andm0(0x0C, 0x54, 4); a.orm0(0x0C, 0x4C, 4)   # both nibbles: no read back
    a.stm_io(0x0C, 0x0F, 2, 0); a.adw(2, 4)
    a.an(CNT, 0xFF); a.jmp("decL", cc="NZ"); a.jmp("blist")
    a.label("oneL")                                                  # the last block, rows 0-3
    fetch(a, 0x4C, True, "c")
    a.ldm_io(0x0C, 0x0F, 2, 0)
    a.andm0(0x0C, 0x54, 4); a.andm(0x4C, 0x14, 4); a.orm0(0x0C, 0x4C, 4)
    a.stm_io(0x0C, 0x0F, 2, 0); a.jmp("blist")
    a.label("decH")                                                  # rows 4-7: read back, then pairs
    fetch(a, 0x4C, True, "d")
    a.ldm_io(0x0C, 0x0F, 2, 0)
    a.andm0(0x0C, 0x5C, 4); a.andm(0x4C, 0x1C, 4); a.orm0(0x0C, 0x4C, 4)
    a.stm_io(0x0C, 0x0F, 2, 0); a.adw(2, 4)
    a.sb(CNT, 1); a.jmp("decL", cc="NZ"); a.jmp("blist")
    escapes(a)
    a.label("bdone"); a.rtn()

    for name, C, tab in (("dskip", CS, SYMS), ("dcnt", CC, SYMC)):
        a.label(name)
        def shit(a, l, tab=tab, C=C):
            a.ldw(0, tab + C.base[l]); a.ld_ro(V, V0, ireg=0); a.rtn()
        emit_decode(a, C, name, shit)

    a.label("refill")                                                # next stream byte into the bit reader
    a.ldm(BIT, BIT, ireg=1, bank1=True)
    a.movrr(T, 0x39); a.an(T, 0xFF); calz(a, "hop")
    a.stc(T); a.rou(BIT); a.rtn()
    a.label("hop")                                                   # IY ran onto a page past a stretch of stream: jump on
    a.movrr0(B0, 0x79)
    for q, tgt in JUMPS:
        a.movrr(0x59, B0); a.sb(0x59, q); a.jmp(f"hp{q}", cc="NZ"); a.ld(0x79, tgt); a.rtn()
        a.label(f"hp{q}")
    a.rtn()
    return a


def pages_free(stream0, code_end):
    pg = list(range(stream0 >> 8, 0x18)) + list(range((code_end + 255) >> 8, 0x39))
    for s, e in XR.high_free(): pg += list(range((s + 255) >> 8, e >> 8))
    return pg


def build(pkl, stop_after=None, delay=None):
    Dk = pickle.load(open(pkl, "rb"))
    shots, order, CS, CC, stream, st = build_stream(Dk)
    assert max(CS.vmax) < 256 and max(CC.vmax) < 256
    cbt = bytearray(2048)
    def adr(b): return (b & 3) * 256 + (b & 0xFC)
    for r, s in enumerate(order):
        a_ = adr(r) if r < 254 else 1024 + adr(r - 254) if r < 510 else adr(r - 510 + 0xFE)
        cbt[a_:a_ + 4] = bytes(lcd_nibbles(Dk["cb"][s]))
    syms, symc = bytes(CS.order), bytes(CC.order)
    shotab = bytes(len(fr) for _, _, fr in shots) + b"\0"
    dtab = bytes(v for d in delay for v in d) if delay else bytes(2 * sum(len(fr) for _, _, fr in shots))
    SYMS = TABS; SYMC = SYMS + len(syms); SHOTS = SYMC + len(symc); DTAB = SHOTS + len(shotab)
    STREAM0 = (DTAB + len(dtab) + 255) & ~255
    code_len = 0
    while True:
        pg = pages_free(STREAM0, CODE + code_len)
        jumps = [((p + 1) & 255, q) for p, q in zip(pg, pg[1:]) if q != p + 1]
        a = emit(CS, CC, (SYMS, SYMC, SHOTS, DTAB, STREAM0, jumps), stop_after, delay); code = a.assemble()
        if len(code) == code_len: break
        code_len = len(code)
    need = (len(stream) + 255) // 256
    assert need <= len(pg), f"stream {len(stream)} B needs {need} pages, {len(pg)} free"
    blobs = [(PA, bytes(cbt)), (TABS, syms + symc + shotab + dtab), (CODE, code)]
    for k in range(need): blobs.append((pg[k] << 8, stream[256 * k:256 * k + 256]))
    dst = os.path.join(ROOT, "out", "rom-vqbyte"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1); XR.place(rom1, blobs)
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    info = dict(code=len(code), stream=len(stream), free=(len(pg) - need) * 256 + 256 * need - len(stream), **st)
    return a.labels, dst, info, model(shots, Dk["cb"]), Dk


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("pkl"); ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--check", default="0,1,2,10,40,80,116,120,126")
    o = ap.parse_args()
    labels, dst, info, want, Dk = build(o.pkl)
    assert all((w == r).all() for w, r in zip(want, Dk["out"]))
    print(f"code {info['code']} B, stream {info['stream']} B ({info['indices']} indices, ~{info['bitbytes']} B of Huffman bits), "
          f"ROM left {info['free']} B")
    ok = True
    for k in [int(x) for x in o.check.split(",") if x]:
        labels, dst, *_ = build(o.pkl, stop_after=k)
        shot = os.path.join(ROOT, "out", "vq-check.pgm")
        P.fxbench(f"wait 2500\npress AC\nwait {400 + 150 * (k + 1)}\nscale 1\nshot {shot}\n", labels, dst)
        got = np.array(D.read_pgm(shot), bool); d = int((got != want[k]).sum()); ok &= d == 0
        print(f"frame {k}: {d} pixels differ")
    def marks(delay):
        labels, dst, *_ = build(o.pkl, stop_after=len(want), delay=delay)
        err = P.fxbench(f"wait 2500\npress AC\nwait {len(want) * 200 + 1000}\n", labels, dst, "A", "B", marks=True)
        return np.array([int(l.split()[1]) for l in err.splitlines() if l.startswith("MARK ")])
    n = len(want); period = 910000 / o.fps
    cum = np.cumsum(Dk.get("slots") or [1] * n)                     # slot ends: held frames take two
    m0 = marks([(0, 0)] * n); dur = np.diff(m0)[:n]
    delays, t, lag = [], 0.0, []
    for k, d in enumerate(dur):                                      # pad each frame to its slot on an absolute clock
        pad = max(0, int(round((cum[k] * period - (t + d)) / 20)))
        hi, lo = divmod(min(pad, 255 * 257), 257); lo = min(lo, 255)
        delays.append((hi, lo)); t += d + 20 * (257 * hi + lo); lag.append(t - cum[k] * period)
    m = marks(delays); real = np.diff(m)[:n]
    end = m[n] - m[0]
    print(f"unpaced frames: mean {dur.mean():.0f}, median {np.median(dur):.0f}, max {dur.max()} cycles; budget {period:.0f} at {o.fps:g} fps")
    print(f"paced: {n} frames in {end / 910000:.2f} s (target {cum[-1] / o.fps:.2f} s); worst lag {max(lag) / period:.2f} frames; "
          f"frames shown late: {sum(l > 1000 for l in lag)}")
    labels, dst, *_ = build(o.pkl, delay=delays)
    rec = os.path.join(ROOT, "out", "vq-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    P.fxbench(f"wait 2500\npress AC\nscale 1\nrecord {rec} 20\nwait {int(cum[-1] / o.fps * 1000) + 2500}\nrecord off\n", labels, dst)
    fr = [np.array(D.read_pgm(os.path.join(rec, f)), bool) for f in sorted(os.listdir(rec))]
    hit = [next((i for i, w in enumerate(want) if (w == f).all()), None) for f in fr]
    seen = sorted({h for h in hit if h is not None})
    print(f"recording: {len(seen)}/{n} model frames seen on the LCD")
    from PIL import Image
    # the LCD's own frames, in play order, each held for its slots (one loop, back to frame 0)
    shown = {}
    for f, h in zip(fr, hit):
        if h is not None and h not in shown: shown[h] = f
    slots = Dk.get("slots") or [1] * n; ms = 1000 / o.fps
    ims = [Image.fromarray(np.where(shown[k], 40, 200).astype(np.uint8)).resize((384, 256), Image.NEAREST) for k in range(n)]
    dur = [int(round(ms * sl)) for sl in slots]
    gif = os.path.join(ROOT, "out", f"rick-vqbyte-casio-{n}.gif")
    ims[0].save(gif, save_all=True, append_images=ims[1:], duration=dur, loop=0, disposal=1, optimize=False); print("wrote", gif)
    print("all checks pass" if ok else "MISMATCH")
