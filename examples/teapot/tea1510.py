#!/usr/bin/env python3
"""Teapot playback with a fixed 1 / (2+W) / 2 bit code: simpler and faster than teahuff.py's Huffman.

Per band, as teahuff.py: leading and trailing zero runs in a header byte stream. Each inner byte is
  0                 a zero byte
  10 + W bits       one of 2**W common values (W = 3: the eight single-bit bytes)
  11                any other value, which follows in the header stream
Bits are read MSB first through a one-byte buffer; literals come byte-aligned from the header stream.
"""
import collections, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import teahuff as H
import teaplay as TP
from asm import Asm, CMD, DAT

NF = 64                         # the experiments' 64-frame loop (they wrap with a mask)
W = 3


class Code:
    def __init__(self, frames, w=W):
        cnt = collections.Counter(v for f in frames for b in H.bands(f) for v in H.trim(b)[2] if v)
        self.w, self.vals = w, [v for v, _ in cnt.most_common(1 << w)]
        self.index = {v: i for i, v in enumerate(self.vals)}

    def tables(self):
        return bytes(self.vals) + b'\xFF'*(256 - len(self.vals))

    def encode(self, img):
        hb, bits = bytearray(), ''
        for band in H.bands(img):
            l, r, mid = H.trim(band); hb += bytes([l, r])
            for v in mid:
                if v == 0: bits += '0'
                elif v in self.index: bits += '10' + format(self.index[v], f"0{self.w}b")
                else: bits += '11'; hb.append(v)
        bits += '0'*(-len(bits) % 8)
        assert len(hb) < 256
        return bytes(hb), bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))

    def decode(self, hb, nb, tab=None):
        bits = iter(''.join(format(x, '08b') for x in nb)); hp, out = 0, []
        for _ in range(8):
            l, r = hb[hp], hb[hp + 1]; hp += 2
            acc, band = 0, [0]*l
            for _ in range(96 - l - r):
                if next(bits) == '1':
                    if next(bits) == '0':
                        acc ^= self.vals[int(''.join(next(bits) for _ in range(self.w)), 2)]
                    else: acc ^= hb[hp]; hp += 1
                band.append(acc)
            out += band + [acc]*r
        return out


def build_code(first, loop=True, delay=TP.DELAY, w=W):
    """bank 0: $20 value index, $25 byte, $26/$27 L/R, $28 frame; bank 1: $46 running xor,
    $47 inner bytes left, $50 bit buffer, $51 bits left + 1, $52 index, $60 count, $63 bands.
    IY bits, IZ header bytes, I0 the value table."""
    a = Asm(H.CODE)
    def bit():                                           # carry <- next bit
        t = f"b{len(a.labels)}"
        a.sb(0x51, 1); a.jmp(t, cc="NZ"); a.ldm(0x50, 0x50, ireg=1); a.ld(0x51, 8)
        a.label(t); a.rou(0x50)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ld0(0x28, first)
    a.label("A")
    F = H.FTAB >> 8
    a.ldw(0, H.FTAB); a.ld_ro(0x40, 0x28); a.ld(0x78, F + 1); a.ld_ro(0x41, 0x28)
    a.movrr0(0x39, 0x40); a.movrr0(0x21, 0x41); a.movrr(0x79, 0x21)
    a.ld(0x78, F + 2); a.ld_ro(0x40, 0x28); a.ld(0x78, F + 3); a.ld_ro(0x41, 0x28)
    a.movrr0(0x3A, 0x40); a.movrr0(0x21, 0x41); a.movrr(0x7A, 0x21)
    a.ldw(0, H.TBASE); a.ld(0x51, 1)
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
        a.label(f"by{half}")
        bit(); a.jmp(f"nz{half}", cc="C")
        a.label(f"out{half}")
        a.stlem(0x46, 0x46, DAT); a.sb(0x47, 1); a.jmp(f"by{half}", cc="NZ"); a.jmp(f"tail{half}")
        a.label(f"nz{half}")
        bit(); a.jmp(f"lit{half}", cc="C")
        for _ in range(w): bit(); a.rou(0x52)
        a.an(0x52, (1 << w) - 1); a.movrr0(0x20, 0x52); a.ld_ro(0x53, 0x20); a.movrr0(0x25, 0x53)
        a.xorrr(0x46, 0x25); a.jmp(f"out{half}")
        a.label(f"lit{half}")
        a.ldm(0x25, 0x25, ireg=2, bank1=False); a.xorrr(0x46, 0x25); a.jmp(f"out{half}")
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


if __name__ == "__main__":
    frames = TP.SEQ(NF)
    for w in (3, 4):
        code = Code(frames, w)
        streams = [code.encode(f) for f in frames]
        for f, (hb, nb) in zip(frames, streams):
            img = TP.image_of(code.decode(hb, nb))
            assert (img[:63, :95] == f).all()
        tot = sum(len(h) + len(n) for h, n in streams)
        print(f"1/{2 + w}/10: {tot} B, {tot/NF:.0f} per frame; round trip exact")
        H.build_code = lambda first, loop=True, delay=TP.DELAY: build_code(first, loop, delay, w)
        for k in (0, 9, 23, 40, 57):
            dst, labels, ncode, ntab, spare = H.build(code, streams, first=k, loop=False)
            cyc, img = TP.shoot(dst, labels)
            print(f"  frame {k:2d}: {cyc:,} cycles ({910000/cyc:.1f} fps), LCD matches: {(img[:63, :95] == frames[k]).all()}")
        print(f"  code {ncode} B, ROM left {spare} B")
