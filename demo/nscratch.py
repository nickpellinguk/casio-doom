"""The scratch scene (record deck), natively: data and twin.

Per frame (g = frame in the scene, A = record angle in 64ths of a turn from a table):
  deck      the static deck (plinth, grooved platter, tone arm, fader track): 8 bands x 96 bytes copied
  label     19 x 3-band square at the centre, one of 16 rotations (A div 4), copied
  glints    3 white radial lines (angles A, A+21, A+42): from radius 10 (a table) stepped out in 8.8
            fixed point, plotted at radii 11 to 26
  tone arm  its part within the glints' reach ORed back on (the glints pass under it)
  fader     the knob: 2 band bytes ORed into 7 columns, from a table by height
  scratch bars: the hand (one of 16 angles, ((A + 24) div 4) mod 16) and the cut word (3 words x 3
            zooms) as run-length sprites;  spin bars: SPIN at one of 3 kick heights
The spec differs from the model in: 64 record angles (16 for the label and hand), glints as 16 dots
each, and the third glint at 21/64 of a turn instead of 2.1 radians.
"""
import math
import numpy as np
import euro as E, nbreak as BR

FPB = E.FPB
NFR = 16 * FPB
CX, CY, R = 40, 33, 27
NA = 64
NONE = 255
LX, LY, LW = 31, 3, 19                      # label square: columns 31-49, bands 3-5
WORDS = ("WIKKA", "WUB", "ZIKK")
WORD_OF = [0, 1, 2, 0]
ZOOMS = (0, 2, 4)


def static_deck():
    S = E.SS
    im, d = E.canvas()
    cx, cy = CX, CY
    d.rectangle([(cx - 34) * S, 2 * S, (cx + 54) * S, 63 * S], outline=1, width=S)
    d.ellipse([(cx - R - 2) * S, (cy - R - 2) * S, (cx + R + 2) * S, (cy + R + 2) * S], fill=1)
    for r in range(R, 9, -3):
        d.ellipse([(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S], outline=0, width=S // 2)
    tonearm(d)
    d.line([((cx + 46) * S, 30 * S), ((cx + 46) * S, 58 * S)], fill=1, width=S)
    return E.down(im)


def tonearm(d):
    S = E.SS; cx, cy = CX, CY
    piv = (cx + 44, 10)
    d.ellipse([(piv[0] - 4) * S, (piv[1] - 4) * S, (piv[0] + 4) * S, (piv[1] + 4) * S], fill=1)
    hd = (cx + 15, cy + 13)
    E.limb(d, piv, (cx + 38, cy + 14), 2); E.limb(d, (cx + 38, cy + 14), hd, 2)
    d.rectangle([(hd[0] - 4) * S, (hd[1] - 2) * S, (hd[0] + 1) * S, (hd[1] + 3) * S], fill=1)


def label_images(deck):
    S = E.SS; out = bytearray()
    for k in range(16):
        a = k * 2 * math.pi / 16
        im, d = E.canvas()
        d.ellipse([(CX - 9) * S, (CY - 9) * S, (CX + 9) * S, (CY + 9) * S], fill=1)       # the circle (mask)
        circ = E.down(im).astype(bool)
        im, d = E.canvas()
        d.pieslice([(CX - 9) * S, (CY - 9) * S, (CX + 9) * S, (CY + 9) * S], math.degrees(a), math.degrees(a) + 90, fill=1)
        d.ellipse([(CX - 1.5) * S, (CY - 1.5) * S, (CX + 1.5) * S, (CY + 1.5) * S], fill=1)
        mark = E.down(im).astype(bool)
        px = deck.copy(); px[circ] = 0; px[circ & mark] = 1
        for b in range(LY, LY + 3): out += bytes(BR.pack_band(px, b)[LX:LX + LW])
    return bytes(out)


def tonearm_sprite():
    """Only the part of the tone arm the glints can reach (the rest stays as drawn in the static deck)."""
    im, d = E.canvas(); tonearm(d)
    yy, xx = np.mgrid[0:E.H, 0:E.W]
    near = (xx - CX) ** 2 + (yy - CY) ** 2 <= 28 ** 2
    ink = np.zeros((E.H, E.W + 64), bool); ink[:, 32:32 + E.W] = E.down(im).astype(bool) & near
    import npump as PU
    return PU.or_sprite(ink)


def trig():
    c = [round(256 * math.cos(2 * math.pi * k / NA)) & 0xFFFF for k in range(NA)]
    s = [round(256 * math.sin(2 * math.pi * k / NA)) & 0xFFFF for k in range(NA)]
    sx = [(CX * 256 + 128 + 10 * (((v + 0x8000) & 0xFFFF) - 0x8000)) & 0xFFFF for v in c]
    sy = [(CY * 256 + 128 + 10 * (((v + 0x8000) & 0xFFFF) - 0x8000)) & 0xFFFF for v in s]
    lo = lambda t: bytes(v & 255 for v in t); hi = lambda t: bytes(v >> 8 for v in t)
    return lo(c), hi(c), lo(s), hi(s), lo(sx), hi(sx), lo(sy), hi(sy)


def fader_table():
    """Per knob height y (34..46): band, byte for that band, byte for the next band."""
    out = bytearray()
    for fy in range(34, 47):
        px = np.zeros((E.H, 1), np.uint8); px[fy - 1:fy + 3, 0] = 1
        b = (fy - 1) // 8
        out += bytes([b, BR.pack_band(px, b)[0], BR.pack_band(px, b + 1)[0] if b < 7 else 0])
    return bytes(out)


def hands():
    out = []
    for k in range(16):
        ha = k * 2 * math.pi / 16; hx, hy = CX + 19 * math.cos(ha), CY + 19 * math.sin(ha)
        im, d = E.canvas(); S = E.SS
        E.limb(d, (hx, hy), (hx - 30, hy + 40), 6)
        d.ellipse([(hx - 5) * S, (hy - 4) * S, (hx + 5) * S, (hy + 5) * S], fill=1)
        for j in range(3):
            fa = ha + 0.5 * (j - 1); E.limb(d, (hx, hy), (hx + 6 * math.cos(fa - 0.6), hy + 6 * math.sin(fa - 0.6)), 2)
        out.append(BR.rle_planes(*BR.stamped(E.down(im), 0, 0), 0))
    return out


def word_sprites():
    out, widths = [], []
    for w in WORDS:
        for z in ZOOMS:
            t = E.text(w, round(8 * (1 + 0.6 * (1 - z / FPB))))
            out.append(BR.rle_planes(*BR.stamped(t, 0, 1, 1, 1), 0)); widths.append(t.shape[1])
    return out, widths


def spin_sprites():
    t = E.text("SPIN", 9)
    return [BR.rle_planes(*BR.stamped(t, 93 - t.shape[1], 2 - h, 1), 0) for h in range(3)]


def frame_tables(widths):
    ang, wi, wc, fy = bytearray(NFR), bytearray(NFR), bytearray(NFR), bytearray(NFR)
    for g in range(NFR):
        b, sub = divmod(g, FPB)
        ang[g] = round(E.deck_angle(g) / (2 * math.pi / NA)) % NA
        fy[g] = 40 + round(6 * math.sin(g * 0.05)) - 34
        if (b // 4) % 2:
            hb = (g * 2) // FPB; z = ZOOMS.index((g * 2) % FPB)
            i = WORD_OF[hb % 4] * 3 + z; w = widths[i]
            wi[g] = i; wc[g] = (min(95 - w, 70 - w // 2) + (2 if E.CUTS[hb % 8] < 0 else 0) + 32) & 255
        else:
            wi[g] = NONE
    sh = bytes(round(2 * (math.exp(-a / 3) if a < 12 else 0)) for a in range(17))
    return dict(ang=ang, wi=wi, wc=wc, fy=fy, sh=sh)


class Data:
    def __init__(self):
        deck = static_deck()
        self.deck = b"".join(bytes(BR.pack_band(deck, b)) for b in range(8))
        self.labels = label_images(deck); self.arm = tonearm_sprite(); self.trig = trig()
        self.fader = fader_table(); self.hands = hands()
        self.words, widths = word_sprites(); self.spins = spin_sprites(); self.t = frame_tables(widths)
        self.nbit = bytes(0xFF ^ (1 << BR.bit(y & 7)) for y in range(64))


def twin(buf, D, g, kage, rows):
    import npump as PU
    t = D.t
    for b in range(8): buf[128 * b:128 * b + 128] = bytes(8) + D.deck[96 * b:96 * b + 96] + bytes(24)
    A = t["ang"][g]; L = A >> 2
    for j in range(3):
        o = 128 * (LY + j) + 8 + LX
        buf[o:o + LW] = D.labels[(L * 3 + j) * LW:(L * 3 + j + 1) * LW]
    clo, chi, slo, shi, xlo, xhi, ylo, yhi = D.trig; rlo, rhi, _ = rows
    for k in (0, 21, 42):
        a = (A + k) % NA
        cs = clo[a] | chi[a] << 8; sn = slo[a] | shi[a] << 8
        X, Y = xlo[a] | xhi[a] << 8, ylo[a] | yhi[a] << 8                # radius 10
        for r in range(16):
            X = (X + cs) & 0xFFFF; Y = (Y + sn) & 0xFFFF
            x, y = X >> 8, Y >> 8
            buf[((rhi[y] << 8 | rlo[y]) + x) - 0x4000] &= D.nbit[y]
    PU.blit_or(buf, D.arm)
    b, v0, v1 = D.fader[3 * t["fy"][g]:3 * t["fy"][g] + 3]
    for c in range(CX + 43, CX + 50):
        buf[128 * b + 8 + c] |= v0; buf[128 * (b + 1) + 8 + c] |= v1
    if t["wi"][g] != NONE:
        BR.rblit(buf, D.hands[((A + 24) >> 2) & 15], 0)
        BR.rblit(buf, D.words[t["wi"][g]], t["wc"][g] - 32)
    else:
        BR.rblit(buf, D.spins[t["sh"][kage]], 0)
