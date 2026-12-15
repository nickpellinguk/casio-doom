"""A small byte-aligned LZ77 for the Z80 player (unpacker: zxplayer.asm `unlz`, about 30 bytes).

Tokens:  0x00-0x7F  literal run of t+1 bytes, which follow
         0x81-0xFF  match of t-0x80+2 bytes (3..129) from 2-byte little-endian back-distance that follows
         0x80       end
Compression is greedy with lazy evaluation over hash chains of 3-byte prefixes; the window is the whole output."""


def pack(data, maxlen=129, chain=256):
    data = bytes(data); n = len(data); out = bytearray(); lit = bytearray(); heads = {}

    def flush():
        while lit:
            run = lit[:128]; out.append(len(run) - 1); out.extend(run); del lit[:128]

    def best(i):
        if i + 3 > n: return 0, 0
        bl, bd = 0, 0
        for j in reversed(heads.get(data[i:i + 3], [])[-chain:]):
            l = 0; m = min(maxlen, n - i)
            while l < m and data[j + l] == data[i + l]: l += 1
            if l > bl: bl, bd = l, i - j
            if l == m: break
        return bl, bd

    def add(i):
        if i + 3 <= n: heads.setdefault(data[i:i + 3], []).append(i)

    i = 0
    while i < n:
        l, d = best(i)
        if l >= 3 and d < 65536:
            l2, _ = best(i + 1) if i + 1 < n else (0, 0)
            if l2 > l + 1:                                   # lazy: a longer match one byte on
                lit.append(data[i]); add(i); i += 1; continue
            flush(); out.append(0x80 + l - 2); out += bytes([d & 255, d >> 8])
            for k in range(i, i + l): add(k)
            i += l
        else:
            lit.append(data[i]); add(i); i += 1
    flush(); out.append(0x80)
    return bytes(out)


def unpack(p):
    out = bytearray(); i = 0
    while True:
        t = p[i]; i += 1
        if t < 0x80: out += p[i:i + t + 1]; i += t + 1
        elif t == 0x80: return bytes(out)
        else:
            l = t - 0x80 + 2; d = p[i] | p[i + 1] << 8; i += 2
            for _ in range(l): out.append(out[-d])
