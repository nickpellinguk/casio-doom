#!/usr/bin/env python3
"""Native player for the Huffman-coded 4x4 VQ stream (vq4.py decisions), fx-7000G / FX-8000G.

Stream (one continuous bit run, MSB first):
  per shot:   static image = block list into a cleared buffer
  per frame:  1 bit base (0 = copy the static image first, 1 = keep the last frame), then a block list
  block list: Huffman skip, Huffman count, count x Huffman index, ... until a count of 0
Blocks are walked in frame-buffer order: block i is the nibble (i & 1: rows 0-3 / 4-7) of the
4 LCD bytes at 4 * (i >> 1) of the 768-byte band-major buffer, so its address is just base + 2i.

Huffman decode is canonical and unrolled by code length, not as a tree: per length l the code so
far is kept as v = code - first_l; one shifted-in bit makes v = 2v + b, and v < count_l means the
symbol is rank base_l + v. A hit at length l reads the symbol straight from rank-ordered tables:
the codebook as 4 planes of 512 bytes (one per column, nibble doubled), the skip and count values
as one byte each.

    python3 examples/rickroll/vqplay.py out/shots/vq4-k512-to10-step1.pkl [--fps 12.5]
"""
import argparse, collections, heapq, os, pickle, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "tools"))
import numpy as np
from asm import Asm, CMD, DAT
import asm as ASM
import drawkernel as D, extrom as XR

HOOK, CODE = 0x7138, 0x1800
CBP, SYMS, SYMC, NEXTPG, SHOTS = 0x0000, 0x0800, 0x0900, 0x0A00, 0x0B00
STREAM0 = 0x0C00
FB, ST = 0x4000, 0x4300                      # frame buffer, static image (768 bytes each)
NB = 384
PERM = np.array([(2 * (i // 48) + (i % 2)) * 24 + (i % 48) // 2 for i in range(NB)])   # stream order -> vq4 order


# ---------------- encoder ----------------
def lengths(freq):
    if len(freq) == 1: return {next(iter(freq)): 1}
    h = [(f, i, (s,)) for i, (s, f) in enumerate(sorted(freq.items()))]; heapq.heapify(h); L = collections.Counter(); t = len(h)
    while len(h) > 1:
        a, b = heapq.heappop(h), heapq.heappop(h)
        for s in a[2] + b[2]: L[s] += 1
        t += 1; heapq.heappush(h, (a[0] + b[0], t, a[2] + b[2]))
    return dict(L)


class Code:
    """Canonical code: rank order, per-length counts and bases, symbol -> (code, len)."""
    def __init__(self, freq):
        L = lengths(freq); self.order = sorted(L, key=lambda s: (L[s], s)); self.maxl = max(L.values())
        self.cnt = [0] * (self.maxl + 1)
        for s in L: self.cnt[L[s]] += 1
        self.base = [sum(self.cnt[:l]) for l in range(self.maxl + 1)]
        code, prev, self.c = 0, 0, {}
        for s in self.order: code <<= L[s] - prev; prev = L[s]; self.c[s] = (code, L[s]); code += 1
        # largest v = code - first_l seen before the compare at each length
        first, f = [0] * (self.maxl + 2), 0
        for l in range(1, self.maxl + 1): first[l] = f; f = (f + self.cnt[l]) << 1
        self.vmax = [(1 << l) - 1 - first[l] for l in range(1, self.maxl + 1)]


def spans(ch):
    i, n, out = 0, len(ch), []
    while True:
        s = 0
        while i < n and not ch[i] and s < 255: i += 1; s += 1
        if i >= n: out.append((s, i, 0)); return out
        j = i + 1 if not ch[i] else i
        while j < n and j - i < 255 and (ch[j] or (j + 1 < n and ch[j + 1])): j += 1
        out.append((s, i, j - i)); i = j


def build_stream(Dk):
    cb = Dk["cb"]; empty = ~cb.any(1)
    shots = []                                        # [(static idx, static spans, [(base, idx, spans)])]
    for r in Dk["rec"]:
        if r[0] == "S":
            assert r[2] == 96; a = r[3][PERM]; shots.append((a, spans(~empty[a]), []))
        else:
            _, n, ci, x, fa, ch = r; assert x == 0
            shots[-1][2].append((ci, fa[PERM], spans(ch[PERM])))
    lists = [(a, sp) for a, sp, fr in shots] + [(fa, sp) for _, _, fr in shots for _, fa, sp in fr]
    CI = Code(collections.Counter(int(idx[f + k]) for idx, sp in lists for _, f, c in sp for k in range(c)))
    CS = Code(collections.Counter(s for _, sp in lists for s, _, _ in sp))
    CC = Code(collections.Counter(c for _, sp in lists for _, _, c in sp))
    bits = []
    def put(code, l): bits.extend((code >> (l - 1 - i)) & 1 for i in range(l))
    def blist(idx, sp):
        for s, f, c in sp:
            put(*CS.c[s]); put(*CC.c[c])
            for k in range(c): put(*CI.c[int(idx[f + k])])
    for a, sp, fr in shots:
        blist(a, sp)
        for ci, fa, sp2 in fr: bits.append(ci); blist(fa, sp2)
    bits += [0] * (-len(bits) % 8)
    stream = np.packbits(np.array(bits, np.uint8)).tobytes()
    return shots, CI, CS, CC, stream


def lcd_nibbles(e):
    """4x4 block (row-major bits) -> 4 bytes, one per column, the nibble doubled (rows 0-3 MSB first)."""
    p = e.reshape(4, 4); return [sum(int(p[r, c]) << (3 - r) for r in range(4)) * 17 for c in range(4)]


def model(shots, cb):
    """Python model of the player: frames as 96x64 bool."""
    def draw(buf, idx, sp):
        for s, f, c in sp:
            for k in range(c): buf[f + k] = cb[idx[f + k]]
    def img(buf):
        o = np.zeros(NB, int); o[PERM] = np.arange(NB)
        b = buf[o].reshape(16, 24, 4, 4).transpose(0, 2, 1, 3).reshape(64, 96); return b.astype(bool)
    out = []
    for a, sp, fr in shots:
        st = np.zeros((NB, 16), np.uint8); draw(st, a, sp); fb = None
        for ci, fa, sp2 in fr:
            if ci == 0: fb = st.copy()
            draw(fb, fa, sp2); out.append(img(fb))
    return out


# ---------------- player ----------------
# bank 1
BIT, V, T, PL, PH, NF, SHL, SHH = 0x50, 0x51, 0x52, 0x60, 0x61, 0x53, 0x62, 0x63
CNT, STOPL, STOPH = 0x64, 0x65, 0x66
# bank 0
B0, V0, K2, S2 = 0x00, 0x01, 0x28, 0x20          # K2/K2+1 = 2, 0; S2/S2+1 = skip, 0


def calz(a, target):                             # CAL if Z (not NZ)
    a.buf += bytes([0x68 | ASM.CC["NZ"], 0, 0]); a.fixups.append((len(a.buf) - 3, target))


def getbit(a):                                   # carry <- next stream bit
    a.biu(BIT); calz(a, "refill")


def emit_decode(a, C, tag, hit):
    """Unrolled canonical decode: V = v; per length one bit in, compare with the count."""
    a.byu(V)
    for l in range(1, C.maxl + 1):
        getbit(a); a.rou(V)
        if C.cnt[l]:
            a.sb(V, C.cnt[l]); a.jmp(f"{tag}{l}", cc="C")
    a.label(f"{tag}bad"); a.jmp(f"{tag}bad")             # unreachable for a complete code
    for l in range(1, C.maxl + 1):
        if C.cnt[l]:
            a.label(f"{tag}{l}"); a.movrr0(V0, V); a.ad(V0, C.cnt[l])    # V0 = v
            hit(a, l)


def emit(CI, CS, CC, nshots, stream_start, stop_after=None, delay=(0, 0)):
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    for k in range(4):
        a.ld(0x54 + k, 0xF0); a.ld(0x5C + k, 0x0F)                   # keep masks (bank 1): low / high nibble
        a.ld0(0x14 + k, 0x0F); a.ld0(0x1C + k, 0xF0)                 # set masks (bank 0)
    a.ld0(K2, 2); a.ld0(K2 + 1, 0); a.ld0(S2 + 1, 0)
    if stop_after is not None: a.ld(STOPL, stop_after & 0xFF); a.ld(STOPH, stop_after >> 8)
    a.label("restart")
    a.ldw(1, stream_start); a.ld(BIT, 0)
    a.ld(SHL, SHOTS & 0xFF); a.ld(SHH, SHOTS >> 8)

    a.label("shot")
    a.movrr0(0x38, SHL); a.movrr0(B0, SHH); a.movrr(0x78, B0)
    a.ldm(NF, NF, ireg=0, bank1=True); a.sb(SHL, 0xFF)               # frames in this shot; next entry
    a.an(NF, 0xFF); a.jmp("restart", cc="NZ", neg=True)
    a.ldw(2, ST - 1); a.ldm_fill(0x48, 0x4F, 0); a.ld(T, 96)          # clear the static image
    a.label("clr"); a.stm(0x48, 0x4F, ireg=2, bank1=True); a.sb(T, 1); a.jmp("clr", cc="NZ")
    a.ld(PL, ST & 0xFF); a.ld(PH, ST >> 8); a.cal("blist")

    a.label("frame")
    a.label("A")
    getbit(a); a.jmp("keep", cc="C")
    a.ldw(0, ST); a.ldw(2, FB - 1); a.ld(T, 96)                       # base = static image
    a.label("cpy"); a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.stm(0x48, 0x4F, ireg=2, bank1=True)
    a.sb(T, 1); a.jmp("cpy", cc="NZ")
    a.label("keep")
    a.ld(PL, FB & 0xFF); a.ld(PH, FB >> 8); a.cal("blist")
    a.ldw(0, FB)                                                     # frame buffer -> LCD
    for half in (0, 1):
        D.gfx_cmd(a, half); a.ld(T, 48)
        a.label(f"lcd{half}"); a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.stlem(0x48, 0x4F, DAT)
        a.sb(T, 1); a.jmp(f"lcd{half}", cc="NZ")
    a.label("B")
    coarse, fine = delay
    if coarse:
        a.ld(0x44, coarse); a.label("dl"); a.ld(0x45, 0xFF); a.label("di")
        a.sb(0x45, 1); a.jmp("di", cc="NZ"); a.sb(0x44, 1); a.jmp("dl", cc="NZ")
    if fine:
        a.ld(0x45, fine); a.label("df"); a.sb(0x45, 1); a.jmp("df", cc="NZ")
    a.label("E")
    if stop_after is not None:
        a.sb(STOPL, 1); a.jmp("go", cc="C", neg=True); a.sb(STOPH, 1); a.jmp("halt", cc="C")
        a.label("go")
    a.sb(NF, 1); a.jmp("frame", cc="NZ"); a.jmp("shot")
    a.label("halt"); a.jmp("halt")

    # ---- block list: P (PL/PH) = buffer + 2i ----
    a.label("blist")
    a.cal("dskip")                                                   # V = skip
    a.movrr0(S2, V); a.addm(PL, S2, 2); a.addm(PL, S2, 2)            # P += 2 * skip
    a.cal("dcnt"); a.an(V, 0xFF); a.jmp("bdone", cc="NZ", neg=True)
    a.movrr0(B0, V); a.movrr(CNT, B0)
    a.movrr0(0x3A, PL); a.an0(0x3A, 0xFC); a.movrr0(B0, PH); a.movrr(0x7A, B0)   # IZ = 4 LCD bytes of block P
    a.movrr0(S2, V); a.movrr0(B0, PL); a.movrr(T, B0)                # T = start of the run
    a.addm(PL, S2, 2); a.addm(PL, S2, 2)                             # P += 2 * count (blocks drawn below)
    a.bit_i(T, 2); a.jmp("decL", cc="NZ")                            # bit 1 clear: the run starts on rows 0-3
    a.jmp("decH")
    def ihit(a, l, nib):
        n = CI.cnt[l]; ch = (n + 63) // 64
        a.movrr(T, V0)                                              # T = v
        for c in range(ch):
            if c < ch - 1: a.sb(T, 64); a.jmp(f"ih{nib}{l}_{c + 1}", cc="C", neg=True)
            a.biu(T); a.biu(T); a.movrr0(0x0C, T)                     # $0C = 4 (v - 64c) mod 256
            a.ldw(0, CBP + 4 * (CI.base[l] + 64 * c)); a.ldm_ro(0x4C, 0x0C, 4, ireg=0)
            a.jmp("w" + nib)
            if c < ch - 1: a.label(f"ih{nib}{l}_{c + 1}")
    for nib, keep, put, other in (("L", 0x54, 0x14, "H"), ("H", 0x5C, 0x1C, "L")):
        a.label("dec" + nib)
        emit_decode(a, CI, "ix" + nib, lambda a, l, nib=nib: ihit(a, l, nib))
        a.label("w" + nib)                                           # draw: keep the other nibble, put this one
        a.ldm_io(0x0C, 0x0F, 2, 0)
        a.andm0(0x0C, keep, 4); a.andm(0x4C, put, 4); a.orm0(0x0C, 0x4C, 4)
        a.stm_io(0x0C, 0x0F, 2, 0)
        if nib == "H": a.adw(2, 4)
        a.sb(CNT, 1); a.jmp("dec" + other, cc="NZ")
        a.jmp("blist")
    a.label("bdone"); a.rtn()

    for name, C, tab in (("dskip", CS, SYMS), ("dcnt", CC, SYMC)):
        a.label(name)
        def shit(a, l, tab=tab, C=C):
            a.ldw(0, tab + C.base[l]); a.ld_ro(V, V0, ireg=0); a.rtn()
        emit_decode(a, C, name, shit)

    a.label("refill")                                                # next stream byte; marker bit in
    a.ldm(BIT, BIT, ireg=1, bank1=True)
    a.movrr(T, 0x39); a.an(T, 0xFF); a.jmp("rf", cc="NZ")
    a.ldw(0, NEXTPG); a.movrr0(B0, 0x79); a.ld_ro(T, B0, ireg=0)      # page crossed: next page of the stream
    a.movrr0(B0, T); a.movrr(0x79, B0)
    a.label("rf")
    a.stc(T); a.rou(BIT); a.rtn()
    return a


def pages_free(code_end):
    """Stream pages, in order: after the tables, after the code, then the freed high window."""
    pg = list(range(STREAM0 >> 8, 0x18)) + list(range((code_end + 255) >> 8, 0x39))
    for s, e in XR.high_free(): pg += list(range((s + 255) >> 8, e >> 8))
    return pg


def build(pkl, stop_after=None, delay=(0, 0)):
    Dk = pickle.load(open(pkl, "rb"))
    shots, CI, CS, CC, stream = build_stream(Dk)
    for C, nm in ((CI, "index"), (CS, "skip"), (CC, "count")):
        assert max(C.vmax) < 256, f"{nm}: v reaches {max(C.vmax)}"
    cbt = bytearray(2048)
    for r, s in enumerate(CI.order):
        cbt[4 * r:4 * r + 4] = bytes(lcd_nibbles(Dk["cb"][s]))
    syms = bytes(CS.order) + bytes(256 - len(CS.order)); symc = bytes(CC.order) + bytes(256 - len(CC.order))
    shotab = bytes(len(fr) for _, _, fr in shots) + b"\0"
    n0 = 0
    while True:
        a = emit(CI, CS, CC, len(shots), STREAM0, stop_after, delay); code = a.assemble()
        if len(code) == n0: break
        n0 = len(code)
    pg = pages_free(CODE + len(code))
    need = (len(stream) + 255) // 256
    assert need <= len(pg), f"stream {len(stream)} B needs {need} pages, {len(pg)} free"
    nxt = bytearray(256)
    for p, q in zip(pg, pg[1:]): nxt[(p + 1) & 255] = q          # indexed by the page the pointer ran into
    blobs = [(CBP, bytes(cbt)), (SYMS, syms), (SYMC, symc), (NEXTPG, bytes(nxt)), (SHOTS, shotab), (CODE, code)]
    for k in range(need): blobs.append((pg[k] << 8, stream[256 * k:256 * k + 256]))
    dst = os.path.join(ROOT, "out", "rom-vq"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1); XR.place(rom1, blobs)
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    free = (len(pg) - need) * 256
    return a.labels, dst, dict(code=len(code), stream=len(stream), tables=2048 + 768 + len(shotab), free=free,
                              maxl=(CI.maxl, CS.maxl, CC.maxl)), model(shots, Dk["cb"]), Dk


def fxbench(script, labels, dst, a="A", b="B", marks=False):
    env = dict(os.environ, BENCH_A=f"{labels[a]:04X}", BENCH_B=f"{labels[b]:04X}")
    if marks: env["BENCH_M"] = f"{labels[a]:04X}"
    sc = os.path.join(ROOT, "out", "vq.txt"); open(sc, "w").write(script)
    r = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env)
    return r.stderr


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("pkl"); ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--check", default="0,1,2,10,40,80,116")
    o = ap.parse_args()
    labels, dst, info, want, Dk = build(o.pkl)
    ref = Dk["out"]
    assert len(want) == len(ref) and all((w == r).all() for w, r in zip(want, ref)), "model differs from vq4"
    print(f"code {info['code']} B, stream {info['stream']} B, tables {info['tables']} B, ROM pages left {info['free']} B; "
          f"longest codes {info['maxl']}")
    ok = True
    for k in [int(x) for x in o.check.split(",")]:
        labels, dst, *_ = build(o.pkl, stop_after=k)
        shot = os.path.join(ROOT, "out", "vq-check.pgm")
        fxbench(f"wait 2500\npress AC\nwait {400 + 150 * (k + 1)}\nscale 1\nshot {shot}\n", labels, dst)
        got = np.array(D.read_pgm(shot), bool); d = int((got != want[k]).sum()); ok &= d == 0
        print(f"frame {k}: {d} pixels differ")
    err = fxbench("wait 2500\npress AC\nwait 20000\n", labels, dst, "A", "B", marks=True)
    m = np.array([int(l.split()[1]) for l in err.splitlines() if l.startswith("MARK ")])
    if len(m) > 2:
        d = np.diff(m)[:len(want)]
        print(f"frame cycles (incl. static decodes): mean {d.mean():.0f}, max {d.max()}, budget {910000 / o.fps:.0f} at {o.fps:g} fps")
    print("all checks pass" if ok else "MISMATCH")
