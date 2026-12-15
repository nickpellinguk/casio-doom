"""Binary (GF(2)) wavelet codec for a 4-grey, 160x200 fat-pixel C128 picture: the reference encoder/decoder.

Picture: 160x200, 2 bits a pixel (black, dark grey, grey, light grey), as the multicolour bitmap shows it.
  1. Each pixel's level is Gray-coded and split into two bit-planes (a step of one level flips one plane).
  2. Each plane gets LEVELS of 2D Haar lifting over GF(2): pairs (a, b) -> s = a, d = a XOR b, along x then y,
     repeated on the s quarter. Smooth areas give d = 0.
  3. Coefficients are written, coarsest first, as quadtrees: per subband, square blocks of side 2^k: bit 0 =
     all zero, 1 = split into four (a 1x1 node's bit is the coefficient). The coarse average (LL) goes raw.
Decoding reverses it: XOR lifting undone finest last. Optionally frames are coded as XOR with the last frame
(temporal), and the finest detail can be dropped (lossy).
Usage: python3 wave.py  -> table of sizes on shot frames, out/c128wave/*.png"""
import os, sys
import numpy as np, cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HI = os.path.join(ROOT, "out", "c128", "hi")
OUT = os.path.join(ROOT, "out", "c128wave"); os.makedirs(OUT, exist_ok=True)
W, H, LEVELS = 160, 200, 3
GREYS = np.array([[0, 0, 0], [80, 80, 80], [120, 120, 120], [200, 200, 200]])   # display (C64 0, 11, 12, 15)
GRAY = np.array([0, 1, 3, 2]); UNGRAY = np.argsort(GRAY)


def grey(i):
    f = cv2.imread(os.path.join(HI, f"{i}.png"), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)


def cuts_for(ids):
    """Four greys for a run of frames: 1D k-means on their brightness, cut halfway between the centres."""
    v = np.concatenate([grey(i).ravel() for i in ids]).astype(np.float32)[:, None]
    _, _, c = cv2.kmeans(v, 4, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1), 3, cv2.KMEANS_PP_CENTERS)
    c = np.sort(c.ravel()); return tuple((c[1:] + c[:-1]) / 2)


def source(i, cuts):
    """Video frame i -> 200x160 levels 0-3 (fat pixels: half width), nearest of the four greys."""
    return np.digitize(grey(i), cuts)


# ---- GF(2) Haar lifting -------------------------------------------------------------------------------------
def fwd(p, levels=LEVELS):
    p = p.copy(); h, w = p.shape
    for _ in range(levels):
        a = p[:h, :w]
        s, d = a[:, 0::2], a[:, 0::2] ^ a[:, 1::2]; a[:] = np.hstack([s, d])
        s, d = a[0::2], a[0::2] ^ a[1::2]; a[:] = np.vstack([s, d])
        h, w = h // 2, w // 2
    return p


def inv(c, levels=LEVELS):
    c = c.copy()
    for l in reversed(range(levels)):
        h, w = H >> l, W >> l; a = c[:h, :w]
        s, d = a[:h // 2], a[h // 2:]; t = np.empty_like(a); t[0::2] = s; t[1::2] = s ^ d; a[:] = t
        s, d = a[:, :w // 2], a[:, w // 2:]; t = np.empty_like(a); t[:, 0::2] = s; t[:, 1::2] = s ^ d; a[:] = t
    return c


def bands(levels=LEVELS):
    """[(name, y0, x0, h, w)] coarsest first: LL, then per level HL, LH, HH."""
    h, w = H >> levels, W >> levels; out = [("LL", 0, 0, h, w)]
    for l in reversed(range(levels)):
        h, w = H >> (l + 1), W >> (l + 1)
        out += [(f"HL{l}", 0, w, h, w), (f"LH{l}", h, 0, h, w), (f"HH{l}", h, w, h, w)]
    return out


# ---- bit stream ---------------------------------------------------------------------------------------------
class Bits:
    def __init__(self, data=None): self.b = [] if data is None else list(data); self.i = 0
    def put(self, v): self.b.append(int(v))
    def get(self): v = self.b[self.i]; self.i += 1; return v
    def bytes(self):
        b = self.b + [0] * (-len(self.b) % 8)
        return bytes(np.packbits(np.array(b, np.uint8)))


def qt_enc(a, bits, y, x, s):
    blk = a[y:y + s, x:x + s]
    if blk.size == 0: return                                    # wholly outside the band: nothing sent
    if s == 1: bits.put(blk[0, 0]); return
    if not blk.any(): bits.put(0); return
    bits.put(1); h = s // 2
    for dy, dx in ((0, 0), (0, h), (h, 0), (h, h)): qt_enc(a, bits, y + dy, x + dx, h)


def qt_dec(a, bits, y, x, s):
    if y >= a.shape[0] or x >= a.shape[1]: return
    if s == 1: a[y, x] = bits.get(); return
    if not bits.get(): return
    h = s // 2
    for dy, dx in ((0, 0), (0, h), (h, 0), (h, h)): qt_dec(a, bits, y + dy, x + dx, h)


def side(h, w):
    s = 1
    while s < max(h, w): s *= 2
    return s


def encode_plane(p, bits, drop=()):
    c = fwd(p)
    for name, y0, x0, h, w in bands():
        b = c[y0:y0 + h, x0:x0 + w]
        if name == "LL":
            for v in b.ravel(): bits.put(v)
        elif name in drop: continue
        else:
            s = side(h, w)
            for y in range(0, h, s):
                for x in range(0, w, s): qt_enc(b, bits, y, x, s)


def decode_plane(bits, drop=()):
    c = np.zeros((H, W), np.uint8)
    for name, y0, x0, h, w in bands():
        b = c[y0:y0 + h, x0:x0 + w]
        if name == "LL":
            b[:] = np.array([bits.get() for _ in range(h * w)], np.uint8).reshape(h, w)
        elif name in drop: continue
        else:
            s = side(h, w)
            for y in range(0, h, s):
                for x in range(0, w, s): qt_dec(b, bits, y, x, s)
    return inv(c)


def planes(lv):
    g = GRAY[lv]; return [(g >> 1) & 1, g & 1]


def unplanes(ps):
    return UNGRAY[(ps[0].astype(int) << 1) | ps[1]]


def encode(lv, prev=None, drop=()):
    bits = Bits()
    for k, p in enumerate(planes(lv)):
        if prev is not None: p = p ^ planes(prev)[k]
        encode_plane(p.astype(np.uint8), bits, drop)
    return bits


def decode(data, prev=None, drop=()):
    bits = Bits(np.unpackbits(np.frombuffer(data, np.uint8)))
    ps = [decode_plane(bits, drop) for _ in range(2)]
    if prev is not None: ps = [p ^ q for p, q in zip(ps, planes(prev))]
    return unplanes(ps)


def show(lv): return GREYS[lv].astype(np.uint8)


def main():
    ks = list(range(66, 93))                                   # shot 7
    cuts = cuts_for(ks); print('grey cuts', np.round(cuts))
    src = [source(i, cuts) for i in ks]
    for lv in src[:3]:
        assert (decode(encode(lv).bytes()) == lv).all()
    raw = W * H // 4
    print(f"shot 7 frames {ks[0]}-{ks[-1]} as 160x200 4-grey; raw {raw} B a frame")
    rows = []
    for label, temporal, drop in [("intra, lossless", False, ()), ("intra, finest HH dropped", False, ("HH0",)),
                                  ("intra, finest level dropped", False, ("HL0", "LH0", "HH0")),
                                  ("XOR with last frame, lossless", True, ()),
                                  ("XOR with last, finest level dropped", True, ("HL0", "LH0", "HH0"))]:
        sizes = []; prev = None; err = []; outs = []
        for lv in src:
            d = encode(lv, prev if temporal else None, drop).bytes()
            rec = decode(d, prev if temporal else None, drop)
            sizes.append(len(d)); err.append((rec != lv).mean()); outs.append(rec)
            prev = rec                                         # the decoder's picture, so errors don't pile up
        zl = None
        print(f"{label:38s} {np.mean(sizes):6.0f} B/frame ({np.mean(sizes) / raw * 100:4.1f}% of raw), "
              f"first {sizes[0]}, wrong px {np.mean(err) * 100:.1f}%")
        rows.append(np.hstack([show(outs[j]) for j in (0, 13, 26)]))
    orig = np.hstack([show(src[j]) for j in (0, 13, 26)])
    sheet = np.vstack([orig] + rows)
    cv2.imwrite(os.path.join(OUT, "shot7.png"), cv2.resize(sheet, None, fx=3, fy=1.5, interpolation=cv2.INTER_NEAREST))
    # what the planes and coefficients look like on one frame
    lv = src[13]; ps = planes(lv)
    vis = np.hstack([np.repeat(ps[0] * 255, 1, 0), fwd(ps[0].astype(np.uint8)) * 255,
                     ps[1] * 255, fwd(ps[1].astype(np.uint8)) * 255]).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, "planes.png"), cv2.resize(vis, None, fx=2, fy=1, interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()
