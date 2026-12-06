"""The b-boy break scene, natively: data, code and a byte-exact Python twin.

Per frame (g = frame in the scene):
  clear bands 0-5, copy the keyboard (bands 6-7, 256 bytes with guards),
  XOR in up to three pressed-key patches (two white keys of the arpeggio, one black on the snare),
  the dancer: one of 12 windmill poses or the freeze, a masked sprite at a column from a table,
  the title: one of 4 heights (from the kick), wobbling sideways, masked.
Sprites are pre-rendered from euro.py's drawing code.  The spec differs from the model only in rounding:
whole-pixel dancer positions and 12 poses a turn.
"""
import math
import numpy as np
import euro as E

FPB = E.FPB
NPOSE = 12
NOKEY = 255
START = sum(n for name, n in E.SONG[:E.SONG.index(("break", 32))])       # first beat of the scene
NFR = 32 * FPB


# ------------------------------------------------------------------ pixels <-> LCD bytes
def bit(r): return 3 - r if r < 4 else 11 - r


def pack_band(img, b):
    """img: 64 x w (1 = dark) -> w bytes of band b."""
    out = np.zeros(img.shape[1], np.uint8)
    for r in range(8): out |= (img[8 * b + r].astype(np.uint8) << bit(r))
    return out


# ------------------------------------------------------------------ sprites
def stamped(bm, x0, y0, border=1, shadow=0):
    """euro.stamp() on a blank screen, as (touched, ink) full-screen planes."""
    t = np.zeros((E.H, E.W + 64), bool); ink = np.zeros_like(t)
    ys, xs = np.nonzero(bm)
    def put(dx, dy, v):
        yy, xx = ys + y0 + dy, xs + x0 + dx + 32
        ok = (yy >= 0) & (yy < E.H) & (xx >= 0) & (xx < t.shape[1])
        t[yy[ok], xx[ok]] = True; ink[yy[ok], xx[ok]] = v
    for s in range(1, shadow + 1): put(s, s, True)
    for dx in range(-border, border + 1):
        for dy in range(-border, border + 1): put(dx, dy, False)
    put(0, 0, True)
    return t, ink


def sprite(t, ink, anchor):
    """Planes (columns offset by 32) -> (blob without header lo, header, left) for BLIT.
    Blob: [lo, hi, nbands, nchunks] then per band, per chunk: 8 keep bytes, 8 ink bytes."""
    cols = np.nonzero(t.any(0))[0]; rows = np.nonzero(t.any(1))[0]
    c0, c1 = cols[0], cols[-1] + 1
    b0, b1 = rows[0] // 8, rows[-1] // 8 + 1
    nch = (c1 - c0 + 7) // 8
    left = c0 - 32 - anchor                                             # screen column = anchor + left
    data = bytearray()
    for b in range(b0, b1):
        keep = 0xFF ^ pack_band(t[:, c0:c0 + 8 * nch], b)
        ink_ = pack_band(ink[:, c0:c0 + 8 * nch], b)
        for c in range(nch):
            data += bytes(keep[8 * c:8 * c + 8]) + bytes(ink_[8 * c:8 * c + 8])
    hdr = bytes([(8 + 128 * (b0 & 1) + left) & 0xFF, 0x40 + b0 // 2, b1 - b0, nch])
    return hdr + data


def dancer_sprites(fmt=None):
    out = []
    for k in range(NPOSE + 1):
        im, d = E.canvas()
        E.bboy(d, 48, 48, k * 2 * math.pi / NPOSE, k == NPOSE)
        fig = E.down(im)
        t, ink = stamped(fig, 0, 0)
        out.append(rle_planes(t, ink, 48))
    return out


TITLE = E.text("B-BOY  BREAK", 11)
TY = [4, 3, 2, 1]                                                        # title heights


def title_sprites():
    w = TITLE.shape[1]
    return [sprite(*stamped(TITLE, 0, y, 1, 1), 0) for y in TY]




# ------------------------------------------------------------------ keyboard
def kb_bytes(pressed):
    px = np.zeros((E.H, E.W), np.uint8)
    E.keyboard(px, 50, pressed)
    out = bytearray()
    for b in (6, 7):
        out += bytes(8) + bytes(pack_band(px, b)) + bytes(24)
    return out                                                           # 256 bytes, bands 6 and 7 with guards


def patch(key):
    """XOR patch for one pressed key: header [lo, hi, 2, 2] + 2 bands x 2 chunks of 8 bytes (only XOR data)."""
    base = np.frombuffer(kb_bytes(set()), np.uint8); one = np.frombuffer(kb_bytes({key}), np.uint8)
    diff = base ^ one
    nz = [i % 128 for i in np.nonzero(diff)[0]]
    c0 = min(nz) if nz else 8
    data = bytearray()
    for b in range(2):
        data += bytes(diff[128 * b + c0:128 * b + c0 + 16])
    return bytes([c0, 0x43, 2, 2]) + bytes(data)                        # band 6 at $4300; c0 counts the guard


def patches():
    return [patch(k) for k in range(E.NKEYS)] + [patch(100 + k) for k in range(E.NKEYS)]


# ------------------------------------------------------------------ per-frame tables
def frame_tables():
    """Pages indexed by g: pose, dancer column, title column, white key 1, white key 2, black key."""
    pose, dx, tx, w1, w2, bk = (bytearray(256) for _ in range(6))
    w = TITLE.shape[1]
    for g in range(NFR):
        b, sub = divmod(g, FPB)
        k = round(g * 0.55 / (2 * math.pi / NPOSE)) % NPOSE
        pose[g] = NPOSE if (E.KICK[b % 16] == "A" and sub < 4) else k
        dx[g] = 48 + round(20 * math.sin(g * 0.04))
        tx[g] = (48 - w // 2 + round(3 * math.sin(g * 0.5))) & 0xFF
        note = E.MELODY[(g * 2 // FPB) % 16]
        if sub < 4: w1[g], w2[g] = note % E.NKEYS, (note + 4) % E.NKEYS
        else: w1[g] = w2[g] = NOKEY
        bk[g] = E.NKEYS + (note + 2) % E.NKEYS
    tv = bytearray(256)
    for age in range(256):
        kick = math.exp(-age / 3) if age < 12 else 0.0
        tv[age] = round(3 * kick)
    return dict(pose=pose, dx=dx, tx=tx, w1=w1, w2=w2, bk=bk, tv=tv)


# ------------------------------------------------------------------ the twin (the same byte operations)
def blit(buf, spr, xa, xor=False):
    lo, hi, nb, nch = spr[:4]; p = 4
    lo = (lo + xa) & 0xFF
    for _ in range(nb):
        adr = (hi << 8 | lo) - 0x4000
        for c in range(nch):
            for i in range(8):
                if xor: buf[adr + i] ^= spr[p + i]
                else: buf[adr + i] = (buf[adr + i] & spr[p + i]) | spr[p + 8 + i]
            p += 8 if xor else 16; adr += 8
        if lo + 128 > 255: hi += 1
        lo = (lo + 128) & 0xFF


RBASE = 8 - 96                              # run-length sprites: band base + 8 - 96 (16-bit), run column + 64,
RCOL = 64                                  # column argument + 32, so anchors from -32 and lefts from -64 work


def rle_planes(t, ink, anchor, gap=2):
    """Planes (columns offset by 32) -> run-length sprite: [base lo, base hi, nbands] then per band
    [nruns] and per run [column, length, (keep, ink) x length]; untouched bytes are skipped (gaps of up
    to `gap` stay inside a run).  Screen address = base + 128 b + (anchor + 32) + column."""
    rows = np.nonzero(t.any(1))[0]
    b0, b1 = rows[0] // 8, rows[-1] // 8 + 1
    base = 0x4000 + 128 * b0 + RBASE
    out = bytearray([base & 0xFF, base >> 8, b1 - b0])
    for b in range(b0, b1):
        keep = 0xFF ^ pack_band(t, b); ink_ = pack_band(ink, b)
        cols = [c for c in range(t.shape[1]) if keep[c] != 0xFF or ink_[c]]
        runs = []
        for c in cols:
            if runs and c - runs[-1][1] <= gap + 1: runs[-1][1] = c
            else: runs.append([c, c])
        out.append(len(runs))
        for c0, c1 in runs:
            col = c0 - 32 - anchor + RCOL
            assert 0 <= col and col + (c1 - c0) < 256, col
            out += bytes([col, c1 - c0 + 1])
            for c in range(c0, c1 + 1): out += bytes([keep[c], ink_[c]])
    return bytes(out)


def rblit(buf, spr, anchor):
    base = (spr[0] | spr[1] << 8) + anchor + 32; nb = spr[2]; p = 3
    for _ in range(nb):
        nr = spr[p]; p += 1
        for _ in range(nr):
            col, n = spr[p], spr[p + 1]; p += 2
            adr = base + col - 0x4000
            for i in range(n):
                if 0 <= adr + i < len(buf): buf[adr + i] = (buf[adr + i] & spr[p]) | spr[p + 1]
                p += 2
        base += 128


class Data:
    def __init__(self):
        self.dancers = dancer_sprites(); self.titles = title_sprites(); self.patches = patches()
        self.kb = kb_bytes(set()); self.t = frame_tables()


def twin(buf, D, g, kage, sage):
    t = D.t
    buf[0:768] = bytes(768)
    buf[768:1024] = D.kb
    for slot in ("w1", "w2"):
        if t[slot][g] != NOKEY: blit(buf, D.patches[t[slot][g]], 0, xor=True)
    if sage < 2: blit(buf, D.patches[t["bk"][g]], 0, xor=True)
    rblit(buf, D.dancers[t["pose"][g]], t["dx"][g])
    blit(buf, D.titles[t["tv"][kage]], t["tx"][g])
