"""Greyscale baseline JPEG for a 160x200 fat-pixel C128 picture: the reference for the 6502 decoder.

make_jpeg() writes a baseline, greyscale JFIF (PIL, standard Huffman tables). decode() is a plain decoder that
does exactly the integer arithmetic of jpegdec.s, so the two can be compared bit for bit:
  - markers: DQT (8-bit, table 0), SOF0 (one component), DHT (DC 0 / AC 0), SOS; FF00 unstuffing; no restarts;
  - Huffman: JPEG F.16 (mincode / maxcode / valptr per length);
  - coefficients dequantised (16-bit);
  - IDCT separable with K[v][x] = round(64 c(v) cos((2x+1) v pi / 16)), c(0) = 1/sqrt2:
        R[u][x] = floor(sum_v F[u][v] K[v][x] / 128),  f[y][x] = floor(sum_u R[u][x] K[u][y] / 128) + 128,
    clamped to 0..255 (the 1/4 of the 2D DCT is the two /128 against K's 64: 64*64/(128*128) = 1/4);
  - to four greys (black, dark grey, light grey, white) by a 4x4 ordered dither in their real brightness:
    level = (G[v] + T) >> 8, G putting the greys at 0, 256, 512, 768, T = 16 * bayer + 8.
Usage: python3 jpeg.py [frame] [quality]"""
import io, os, sys
import numpy as np, cv2
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HI = os.path.join(ROOT, "out", "c128", "hi")
OUT = os.path.join(ROOT, "out", "c128jpeg"); os.makedirs(OUT, exist_ok=True)
W, H = 160, 200
ZZ = np.array([0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,
               7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31,
               39, 46, 53, 60, 61, 54, 47, 55, 62, 63])
K = np.array([[round(64 * (1 / np.sqrt(2) if v == 0 else 1) * np.cos((2 * x + 1) * v * np.pi / 16)) for x in range(8)]
              for v in range(8)], int)
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])
CODE = np.array([0, 1, 3, 2])                       # level -> multicolour bit pair: 00 black, 01 dark grey (11),
LUMA = [0, 68, 149, 255]                            # 11 light grey (15), 10 white (1): C64 brightness of each
GREYS = np.array([[l] * 3 for l in LUMA])
# brightness -> dither space: the four greys at 0, 256, 512, 768, linear between
G = np.round(np.interp(np.arange(256), LUMA, [0, 256, 512, 768])).astype(int).clip(0, 767)


def source(i):
    f = cv2.imread(os.path.join(HI, f"{i}.png"), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)


def make_jpeg(img, q):
    b = io.BytesIO(); Image.fromarray(img).save(b, "JPEG", quality=q, optimize=False, progressive=False)
    return b.getvalue()


class Reader:
    def __init__(self, d, p): self.d, self.p, self.buf, self.n = d, p, 0, 0
    def bit(self):
        if self.n == 0:
            b = self.d[self.p]; self.p += 1
            if b == 0xFF: self.p += 1                   # FF00 -> FF
            self.buf, self.n = b, 8
        self.n -= 1
        return (self.buf >> self.n) & 1
    def bits(self, s):
        v = 0
        for _ in range(s): v = (v << 1) | self.bit()
        return v


def huff_table(counts, vals):
    mincode, maxcode, valptr = [0] * 17, [-1] * 17, [0] * 17
    code = 0; k = 0
    for l in range(1, 17):
        valptr[l] = k; mincode[l] = code
        code += counts[l - 1]; k += counts[l - 1]
        maxcode[l] = code - 1 if counts[l - 1] else -1
        code <<= 1
    return mincode, maxcode, valptr, vals


def huff(r, t):
    mincode, maxcode, valptr, vals = t
    code = r.bit(); l = 1
    while code > maxcode[l]:
        code = (code << 1) | r.bit(); l += 1
    return vals[valptr[l] + code - mincode[l]]


def extend(v, s):
    return v - (1 << s) + 1 if s and v < (1 << (s - 1)) else v


def parse(d):
    p = 2; qt = None; dc = ac = None; w = h = 0
    while True:
        assert d[p] == 0xFF; m = d[p + 1]; ln = d[p + 2] << 8 | d[p + 3]; seg = d[p + 4:p + 2 + ln]
        if m == 0xDB: qt = np.frombuffer(seg[1:65], np.uint8).astype(int)       # zig-zag order
        elif m == 0xC0: h, w = seg[1] << 8 | seg[2], seg[3] << 8 | seg[4]
        elif m == 0xC4:
            j = 0
            while j < len(seg):
                tc = seg[j] >> 4; counts = list(seg[j + 1:j + 17]); n = sum(counts)
                t = huff_table(counts, list(seg[j + 17:j + 17 + n])); j += 17 + n
                if tc == 0: dc = t
                else: ac = t
        elif m == 0xDA: return qt, dc, ac, w, h, p + 2 + ln
        p += 2 + ln


def idct(F):
    R = (F @ K) >> 7                                   # rows: R[u][x]
    f = (K.T @ R) >> 7                                  # columns: f[y][x] = sum_u K[u][y] R[u][x]
    return np.clip(f + 128, 0, 255)


def decode(d):
    """-> Y (200x160, 0..255), levels (0..3), bitmap codes."""
    qt, dct, act, w, h, p = parse(d)
    assert (w, h) == (W, H)
    r = Reader(d, p); Y = np.zeros((H, W), int); pred = 0
    for by in range(H // 8):
        for bx in range(W // 8):
            F = np.zeros(64, int)
            s = huff(r, dct); pred += extend(r.bits(s), s); F[0] = pred * qt[0]
            k = 1
            while k < 64:
                rs = huff(r, act); rr, s = rs >> 4, rs & 15
                if s == 0:
                    if rr == 15: k += 16; continue
                    break
                k += rr; F[ZZ[k]] = extend(r.bits(s), s) * qt[k]; k += 1
            Y[by * 8:by * 8 + 8, bx * 8:bx * 8 + 8] = idct(F.reshape(8, 8))
    T = np.tile(BAYER * 16 + 8, (H // 4, W // 4))
    lv = (G[Y] + T) >> 8
    return Y, lv, CODE[lv]


def main():
    i = int(sys.argv[1]) if len(sys.argv) > 1 else 79
    q = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    src = source(i); d = make_jpeg(src, q)
    Y, lv, _ = decode(d)
    ref = np.array(Image.open(io.BytesIO(d)).convert("L")).astype(int)
    print(f"frame {i}, quality {q}: {len(d)} bytes; this decoder vs PIL's: max diff {np.abs(Y - ref).max()}, "
          f"mean {np.abs(Y - ref).mean():.2f}; PSNR vs source {10 * np.log10(255 ** 2 / ((Y - src) ** 2).mean()):.1f} dB")
    img = np.hstack([np.repeat(src[..., None], 3, -1), np.repeat(Y[..., None], 3, -1), GREYS[lv]]).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, f"ref{i}.png"), cv2.resize(img, None, fx=4, fy=2, interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()
