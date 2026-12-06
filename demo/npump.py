"""PUMP IT UP, natively: data and a byte-exact Python twin.

Per frame (g = frame in the scene):
  rays      one of 4 phases (a 22.5-degree turn repeats); only the left half is stored, the right half is
            the mirrored phase copied backwards (LDMD reads down, STM writes up: columns reversed for free)
  boombox   one of 4 kick levels (lower and bigger cones), ORed on so the rays show through
  word      PUMP / IT / UP! / UP!, one of 3 zoom steps a beat (the model has 6), masked, clipped to the screen
The spec differs from the model in rounding: 4 ray phases, 4 boombox levels, and the rays mirrored
about column 47.5.
"""
import math
import numpy as np
import euro as E, nbreak as BR

FPB = E.FPB
NPH = 4
WORDS = ["PUMP", "IT", "UP!"]
WORD_OF_BEAT = [0, 1, 2, 2]
ZOOM_SUBS = [0, 2, 5]                      # the 3 stored sizes are the model's at these frames of the beat
ZOOM_OF_SUB = [0, 1, 1, 2, 2, 2]
NZ = len(ZOOM_SUBS)
NFR = 16 * FPB


def rays_left(k):
    """Left half (cols 0-47) of the rays at phase k, as 8 bands x 48 bytes."""
    yy, xx = np.mgrid[0:E.H, 0:48]
    ang = np.arctan2(yy - 32, xx - 47.5) + k * math.pi / 32
    px = ((np.floor(ang * 16 / math.pi) % 2 == 0) & (0.35 > E.BAYER[yy % 4, xx % 4])).astype(np.uint8)
    return b"".join(bytes(BR.pack_band(px, b)) for b in range(8))


def or_sprite(ink):
    """ink plane (columns offset by 32) -> [lo, hi, nbands, nchunks] + per band, per chunk 8 ink bytes."""
    cols = np.nonzero(ink.any(0))[0]; rows = np.nonzero(ink.any(1))[0]
    c0, c1 = cols[0], cols[-1] + 1; b0, b1 = rows[0] // 8, rows[-1] // 8 + 1
    nch = (c1 - c0 + 7) // 8
    data = bytearray()
    for b in range(b0, b1):
        data += bytes(BR.pack_band(ink[:, c0:c0 + 8 * nch], b))
    return bytes([(8 + 128 * (b0 & 1) + c0 - 32) & 0xFF, 0x40 + b0 // 2, b1 - b0, nch]) + bytes(data)


def boxes():
    out = []
    for q in range(4):
        im, d = E.canvas(); E.boombox(d, 48, 44 - q, q / 3)
        fig = E.down(im).astype(bool)
        ink = np.zeros((E.H, E.W + 64), bool); ink[:, 32:32 + E.W] = fig
        out.append(or_sprite(ink))
    return out


def words():
    out = []
    for w in WORDS:
        for sub in ZOOM_SUBS:
            zoom = 1 + 1.2 * (1 - sub / FPB) ** 2
            bm = E.text(w, round(14 * zoom), slant=0.2)
            h, wd = bm.shape
            t, ink = BR.stamped(bm, 48 - wd // 2, 15 - h // 2, 2, 1)
            t[:, :32] = False; t[:, 32 + E.W:] = False; ink &= t
            out.append(BR.sprite(t, ink, 0))
    return out


def frame_tables():
    ph, wi = bytearray(256), bytearray(256)
    for g in range(NFR):
        b, sub = divmod(g, FPB)
        ph[g] = round((g * 0.08 % (math.pi / 8)) / (math.pi / 32)) % NPH
        wi[g] = WORD_OF_BEAT[b % 4] * NZ + ZOOM_OF_SUB[sub]
    bq = bytearray(256)
    for age in range(256):
        bq[age] = round(3 * (math.exp(-age / 3) if age < 12 else 0.0))
    return dict(ph=ph, wi=wi, bq=bq)


class Data:
    def __init__(self):
        self.rays = [rays_left(k) for k in range(NPH)]
        self.boxes = boxes(); self.words = words(); self.t = frame_tables()


def blit_or(buf, spr):
    lo, hi, nb, nch = spr[:4]; p = 4
    for _ in range(nb):
        adr = (hi << 8 | lo) - 0x4000
        for i in range(8 * nch): buf[adr + i] |= spr[p + i]
        p += 8 * nch
        if lo + 128 > 255: hi += 1
        lo = (lo + 128) & 0xFF


def twin(buf, D, g, kage):
    k = D.t["ph"][g]; m = (NPH - k) % NPH
    for b in range(8):
        base = 128 * b + 8
        buf[base:base + 48] = D.rays[k][48 * b:48 * b + 48]
        buf[base + 48:base + 96] = D.rays[m][48 * b:48 * b + 48][::-1]
    blit_or(buf, D.boxes[D.t["bq"][kage]])
    BR.blit(buf, D.words[D.t["wi"][g]], 0)
