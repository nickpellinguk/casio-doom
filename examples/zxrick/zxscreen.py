"""ZX Spectrum screen memory: 6144-byte bitmap in the Spectrum's interleaved row order, then 768 attributes.

Attribute byte: FLASH (bit 7, unused here), BRIGHT (6), PAPER (5-3), INK (2-0). A set bitmap bit is ink.
The palette is Fuse's: 0xC0 for normal intensity, 0xFF for BRIGHT.
"""
import numpy as np

PALETTE = np.array([[(0xFF if b else 0xC0) * ((c >> 1) & 1), (0xFF if b else 0xC0) * ((c >> 2) & 1),
                     (0xFF if b else 0xC0) * (c & 1)] for b in (0, 1) for c in range(8)], np.uint8)   # GRB bits: 1 blue, 2 red, 4 green
ROW = np.array([((y & 0xC0) << 5) | ((y & 7) << 8) | ((y & 0x38) << 2) for y in range(192)])      # bitmap offset of row y


def attr_byte(bright, ink, paper):
    return (bright << 6) | (paper << 3) | ink


def pack(ink, attr):
    """ink: 192 x 256 bool, attr: 24 x 32 bytes -> 6912-byte SCR."""
    bm = np.packbits(ink.astype(np.uint8), axis=1)            # 192 x 32, MSB = leftmost pixel
    scr = np.zeros(6912, np.uint8)
    scr[ROW[:, None] + np.arange(32)] = bm
    scr[6144:] = attr.ravel()
    return scr.tobytes()


def render(scr):
    """6912-byte SCR -> 192 x 256 x 3 RGB, as the Spectrum shows it."""
    s = np.frombuffer(scr, np.uint8)
    bits = np.unpackbits(s[ROW[:, None] + np.arange(32)], axis=1).astype(bool)          # 192 x 256
    a = s[6144:6912].reshape(24, 32)
    a = np.repeat(np.repeat(a, 8, 0), 8, 1)
    br = (a >> 6) & 1; ink = br * 8 + (a & 7); paper = br * 8 + ((a >> 3) & 7)
    return PALETTE[np.where(bits, ink, paper)]
