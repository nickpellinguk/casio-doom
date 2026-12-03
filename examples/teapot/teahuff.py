#!/usr/bin/env python3
"""Teapot playback with a static Huffman code: teaplay.py's frames, about a fifth smaller.

Per LCD band (96 column bytes of XOR edge flags), two header bytes give its leading and trailing
zero runs; the bytes between are Huffman-coded from one static code shared by all frames. Its
alphabet is the K most common inner values (zero included) plus an escape, whose byte follows in
the header stream. Two streams per frame:
  bytes:  per band L, R (an empty band: 96, 0), escaped values in decode order;
  bits:   the inner symbols' codes, MSB first, padded to a byte.
Native decode is a state machine on nibbles: state = a node of the code tree (codes are at least
4 bits, so a nibble ends at most one symbol); three ROM tables give, per (state, nibble), the
symbol ended (or none), the next state's page and its low nibble. The decoder fills each band into
a RAM buffer with a running xor, then streams it to the LCD.
"""
import collections, heapq, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import extrom
import teaplay as TP
from asm import Asm, CMD, DAT

NF = 64                         # the experiments' 64-frame loop (they wrap with a mask)
K = 48                          # coded values (plus the escape)
MINLEN = 2                      # shortest code: a nibble ends at most two symbols
NONE, ESC = 0xFF, 0xFE          # table symbol bytes; these two values are always escaped
CODE, FTAB, TBASE = 0x8000, 0x8400, 0x8800


# ---------------------------------------------------------------- offline

def bands(img):
    L = TP.lcd_bytes(TP.flags(img))
    return [L[b*96:(b + 1)*96] for b in range(8)]


def trim(band):
    nz = [i for i, v in enumerate(band) if v]
    if not nz: return 96, 0, []
    return nz[0], 95 - nz[-1], band[nz[0]:nz[-1] + 1]


class Code:
    def __init__(self, frames, k=K):
        cnt = collections.Counter(v for f in frames for b in bands(f) for v in trim(b)[2])
        vals = [v for v, _ in cnt.most_common() if v not in (NONE, ESC)][:k]
        esc = sum(c for v, c in cnt.items() if v not in vals)
        w = {v: cnt[v] for v in vals}; w[ESC] = max(esc, 1)
        h = [(c, i, [v]) for i, (v, c) in enumerate(w.items())]; heapq.heapify(h); n = len(h)
        ln = dict.fromkeys(w, 0)
        while len(h) > 1:
            a, b = heapq.heappop(h), heapq.heappop(h)
            for v in a[2] + b[2]: ln[v] += 1
            heapq.heappush(h, (a[0] + b[0], n, a[2] + b[2])); n += 1
        ln = {v: max(l, MINLEN) for v, l in ln.items()}        # a nibble ends at most 4/MINLEN symbols
        while True:                                            # spend the slack on the commonest
            kr = sum(2.0**-l for l in ln.values())
            c = [v for v in ln if ln[v] > MINLEN and kr + 2.0**-ln[v] <= 1]
            if not c: break
            v = max(c, key=lambda v: w[v]); ln[v] -= 1
        self.vals, self.codes, code, prev = set(vals), {}, 0, None
        for v in sorted(ln, key=lambda v: (ln[v], -w[v])):   # canonical codes
            if prev is not None: code = (code + 1) << (ln[v] - prev)
            self.codes[v] = format(code, f"0{ln[v]}b"); prev = ln[v]
        self.root = ['N', None, None]; self.nodes = [self.root]
        for v, c in self.codes.items():
            t = self.root
            for k, bit in enumerate(c):
                if k == len(c) - 1: t[1 + int(bit)] = ('L', v); break
                if t[1 + int(bit)] is None:
                    t[1 + int(bit)] = ['N', None, None]; self.nodes.append(t[1 + int(bit)])
                t = t[1 + int(bit)]
        self.index = {id(t): i for i, t in enumerate(self.nodes)}        # root is state 0
        self.G = (len(self.nodes) + 3) // 4                         # table pages

    def page(self, s): return (TBASE >> 8) + (s >> 2)

    def tables(self):
        """G pages, 4 states each: at nibble*16 + 4*(s%4), the first symbol ended (NONE if none),
        the next state's page and 4*(its s%4), the second symbol (or NONE)."""
        out = bytearray(b'\xFF'*(0x100*self.G))
        for s, node in enumerate(self.nodes):
            for nib in range(16):
                t, syms = node, []
                for k in (3, 2, 1, 0):
                    t = t[1 + (nib >> k & 1)] or ('L', NONE)    # never used: an unfilled branch
                    if t[0] == 'L': syms.append(t[1]); t = self.root
                assert len(syms) <= 2
                syms += [NONE]*(2 - len(syms))
                ns = self.index[id(t)]
                o = 0x100*(s >> 2) + nib*16 + 4*(s & 3)
                out[o:o + 4] = bytes([syms[0], self.page(ns), 4*(ns & 3), syms[1]])
        return bytes(out)

    def encode(self, img):
        hb, bits = bytearray(), ''
        for band in bands(img):
            l, r, mid = trim(band)
            hb += bytes([l, r])
            for v in mid:
                if v in self.vals: bits += self.codes[v]
                else: bits += self.codes[ESC]; hb.append(v)
        bits += '0'*(-len(bits) % 8)
        assert len(hb) < 256
        return bytes(hb), bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))

    def decode(self, hb, nb, tab):
        """The native decoder's steps, from the tables: LCD bytes (8 x 96)."""
        hp, out, page, s, nibs, pend = 0, [], TBASE >> 8, 0, [], []
        for x in nb: nibs += [x >> 4, x & 15]
        nibs = iter(nibs)
        for _ in range(8):
            l, r = hb[hp], hb[hp + 1]; hp += 2
            acc, band, n = 0, [0]*l, 96 - l - r
            while len(band) < 96 - r:
                if not pend:
                    o = (page - (TBASE >> 8))*0x100 + next(nibs)*16 + s
                    pend = [v for v in (tab[o], tab[o + 3]) if v != NONE]
                    page, s = tab[o + 1], tab[o + 2]
                    continue
                sym = pend.pop(0)
                if sym == ESC: sym = hb[hp]; hp += 1
                acc ^= sym; band.append(acc)
            out += band + [acc]*r
        return out


# ---------------------------------------------------------------- native

def build_code(first, loop=True, delay=TP.DELAY):
    """Registers: bank 0 $12 stream byte, $20 table offset, $23/$24 state (page, 4*(s%4)),
    $25 symbol, $26/$27 band's L/R, $28 frame, $2B a second symbol left over (or NONE);
    bank 1 $41 nibble, $48-$4B table entry, $46 running xor, $47 inner bytes left, $60 count,
    $62 nibble phase (1: the low nibble is next), $63 bands left. IY bits, IZ header bytes, I0 tables."""
    a = Asm(CODE)
    def emit(done, r=0x48):               # $25 symbol, r symbol + 1: xor it in, out to the LCD
        t = f"e{len(a.labels)}"
        a.sb(r, 0xFF); a.jmp(t, cc="NZ")                          # escape: the byte follows
        a.ldm(0x25, 0x25, ireg=2, bank1=False)
        a.label(t); a.xorrr(0x46, 0x25); a.stlem(0x46, 0x46, DAT); a.sb(0x47, 1)
        a.jmp(done, cc="NZ", neg=True)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ld0(0x28, first)
    a.label("A")
    a.ldw(0, FTAB); a.ld_ro(0x40, 0x28); a.ld(0x78, (FTAB >> 8) + 1); a.ld_ro(0x41, 0x28)
    a.movrr0(0x39, 0x40); a.movrr0(0x21, 0x41); a.movrr(0x79, 0x21)          # IY = bit stream
    a.ld(0x78, (FTAB >> 8) + 2); a.ld_ro(0x40, 0x28); a.ld(0x78, (FTAB >> 8) + 3); a.ld_ro(0x41, 0x28)
    a.movrr0(0x3A, 0x40); a.movrr0(0x21, 0x41); a.movrr(0x7A, 0x21)          # IZ = header bytes
    a.ld0(0x38, 0); a.ld0(0x23, TBASE >> 8); a.ld0(0x24, 0); a.ld(0x62, 0); a.ld0(0x2B, NONE)
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x63, 4)
        a.label(f"band{half}")
        a.ldm(0x26, 0x27, ireg=2, bank1=False); a.ld(0x46, 0)
        a.movrr(0x60, 0x26); a.an(0x60, 0xFF); a.jmp(f"sl{half}", cc="NZ", neg=True)
        a.label(f"ll{half}"); a.stlem(0x46, 0x46, DAT); a.sb(0x60, 1); a.jmp(f"ll{half}", cc="NZ")
        a.label(f"sl{half}")
        a.ld(0x47, 96); a.subrr(0x47, 0x26); a.subrr(0x47, 0x27); a.an(0x47, 0xFF)
        a.jmp(f"tail{half}", cc="NZ", neg=True)
        a.movrr(0x48, 0x2B); a.ld0(0x2B, NONE); a.movrr0(0x25, 0x48); a.sb(0x48, NONE)
        a.jmp(f"np{half}", cc="NZ", neg=True)                           # a symbol left over
        emit(f"tail{half}")
        a.label(f"np{half}")
        a.an(0x62, 0xFF); a.jmp(f"lo{half}", cc="NZ")
        for lo in (False, True):
            t = f"{half}{int(lo)}"
            a.label(f"{'lo' if lo else 'hi'}{half}")
            if lo:
                a.movrr(0x41, 0x12); a.rou(0x41); a.rou(0x41); a.rou(0x41); a.rou(0x41)
            else:
                a.ldm(0x12, 0x12, ireg=1, bank1=False); a.movrr(0x41, 0x12)
            a.an(0x41, 0xF0); a.orrr(0x41, 0x24); a.movrr0(0x20, 0x41)
            a.movrr(0x78, 0x23); a.ldm_ro(0x48, 0x20, 4)
            a.movrr0(0x23, 0x49); a.movrr0(0x24, 0x4A)
            a.movrr0(0x25, 0x48); a.sb(0x48, NONE); a.jmp(f"nx{t}", cc="NZ", neg=True)
            emit(f"end{t}")
            a.movrr0(0x25, 0x4B); a.sb(0x4B, NONE); a.jmp(f"nx{t}", cc="NZ", neg=True)
            emit(f"enx{t}", 0x4B)
            a.jmp(f"nx{t}")
            a.label(f"end{t}"); a.movrr0(0x2B, 0x4B)                   # the second symbol waits
            a.label(f"enx{t}"); a.ld(0x62, 0 if lo else 1); a.jmp(f"tail{half}")
            a.label(f"nx{t}")
        a.jmp(f"hi{half}")
        a.label(f"tail{half}")
        a.movrr(0x60, 0x27); a.an(0x60, 0xFF); a.jmp(f"st{half}", cc="NZ", neg=True)
        a.label(f"lr{half}"); a.stlem(0x46, 0x46, DAT); a.sb(0x60, 1); a.jmp(f"lr{half}", cc="NZ")
        a.label(f"st{half}")
        a.sb(0x63, 1); a.jmp(f"band{half}", cc="NZ")
    a.label("B")
    if not loop: a.jmp("B")
    if delay:
        a.ld(0x58, delay); a.ld(0x59, 0)
        a.label("dl"); a.sb(0x59, 1); a.jmp("dl", cc="NZ"); a.sb(0x58, 1); a.jmp("dl", cc="NZ")
    a.ad(0x28, 1); a.an0(0x28, NF - 1)
    a.jmp("A")
    return a


def build(code, streams, first=0, loop=True, name="rom-teahuff", delay=TP.DELAY):
    a = build_code(first, loop, delay); prog = a.assemble()
    assert CODE + len(prog) <= FTAB
    tab = code.tables()
    taken = [(CODE, CODE + len(prog)), (FTAB, FTAB + 0x400), (TBASE, TBASE + len(tab))]
    free = [(0x0000, 0x4000)] + list(extrom.high_free())
    for t0, t1 in taken:
        nf = []
        for x, y in free:
            if t1 <= x or y <= t0: nf.append((x, y)); continue
            if x < t0: nf.append((x, t0))
            if t1 < y: nf.append((t1, y))
        free = nf
    blobs, adr = [], []
    for hb, nb in streams:
        for d in (nb, hb):
            k = next(i for i, (x, y) in enumerate(free) if y - x >= len(d))
            x, y = free[k]; free[k] = (x + len(d), y); adr.append(x); blobs.append((x, d))
    nba, hba = adr[0::2], adr[1::2]
    pad = [0]*(256 - NF)
    ftab = bytes([x & 0xFF for x in nba] + pad + [x >> 8 for x in nba] + pad +
                 [x & 0xFF for x in hba] + pad + [x >> 8 for x in hba] + pad)
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, [(CODE, prog), (FTAB, ftab), (TBASE, tab)] + blobs)
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(prog), len(tab), sum(y - x for x, y in free)


if __name__ == "__main__":
    frames = TP.SEQ(NF)
    code = Code(frames); tab = code.tables()
    streams = [code.encode(f) for f in frames]
    for f, (hb, nb) in zip(frames, streams):
        img = TP.image_of(code.decode(hb, nb, tab))
        assert (img[:63, :95] == f).all() and not img[63].any() and not img[:, 95].any()
    tot = sum(len(h) + len(n) for h, n in streams)
    print(f"K={K}: {len(code.nodes)} states, tables {len(tab)} B; {NF} frames {tot} B, {tot/NF:.0f} per frame "
          f"(headers+escapes {sum(len(h) for h, _ in streams)/NF:.0f}); round trip exact")
    for k in (0, 9, 23, 40, 57):
        dst, labels, ncode, ntab, spare = build(code, streams, first=k, loop=False)
        cyc, img = TP.shoot(dst, labels)
        print(f"frame {k:2d}: {cyc:,} cycles ({910000/cyc:.1f} fps), LCD matches: {(img[:63, :95] == frames[k]).all()}")
    print(f"code {ncode} B, tables {ntab} B, ROM left {spare} B")
