#!/usr/bin/env python3
"""Precompute a corridor frame into the fx-7000G LCD byte layout.

The native blitter streams these bytes straight to the HD44352, so all the
ray-casting maths happens here, once, in Python -- the calculator does none.

LCD nibble addressing (from fxrun's Pixel()):
    w   = y mod 8
    idx = (y div 8)*192 + x*2 + (w div 4)      # nibble index, 0..767 per bank
    bit = $8 shr (w mod 4)                      # which of 4 pixels in the nibble
Bank 0 holds nibbles 0..767 (screen rows 0..31), bank 1 holds rows 32..63.
STLEM sends a register's low nibble then high nibble, so each byte packs two
consecutive nibble indices low-first: byte[k] = n[2k] | (n[2k+1] << 4).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "examples", "corridor"))


def frame_nibbles(off=0.0):
    """Return 1536 nibbles (bank0: 0..767, bank1: 768..1535) for rotation off."""
    import model
    img = model.render(off)            # 95x63, 0=black
    px = img.load()
    nib = bytearray(1536)
    for y in range(63):                # model image is 63 tall; row 63 stays blank
        w = y % 8
        bit = 0x8 >> (w % 4)
        base = (y // 8) * 192 + (w // 4)
        for x in range(95):
            if px[x, y] == 0:          # black pixel
                nib[base + x * 2] |= bit
    return nib


def pack(nib):
    """Pack 1536 nibbles -> 768 bytes (2 banks x 384), low nibble first."""
    out = bytearray(768)
    for k in range(768):
        out[k] = nib[2 * k] | (nib[2 * k + 1] << 4)
    return bytes(out)


def frame_bytes(off=0.0):
    return pack(frame_nibbles(off))


# band 0 = nibbles 0..191 (screen rows 0..7) = the fully-static ceiling top.
# It is bytes 0..95 of a packed frame; the dynamic remainder is bytes 96..767.
STATIC_BYTES = 96          # band 0
DYNAMIC_OFF = 96           # bank0 from nibble 192 onward + all of bank1


def static_band0(off=0.0):
    return frame_bytes(off)[:STATIC_BYTES]


def frame_dynamic(off=0.0):
    """Bytes for the changing region: bank0 nibbles 192..767 then bank1 0..767."""
    return frame_bytes(off)[DYNAMIC_OFF:]      # 672 bytes


if __name__ == "__main__":
    off = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    data = frame_bytes(off)
    out = os.path.join(HERE, os.pardir, "out", f"frame_{int(off)}.bin")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "wb").write(data)
    print(f"{len(data)} bytes -> {out}")
    # quick sanity: how many black pixels
    nib = frame_nibbles(off)
    bits = sum(bin(n).count("1") for n in nib)
    print(f"black pixels: {bits}")
