#!/usr/bin/env python3
"""Pack the rendered shots for the fx-7000G and report the size.

Frame model: every frame is drawn on top of a BASE, which is either
  * the shot's static frame (stored once per shot; for a panning shot it is wider than the screen and the
    frame carries a pixel offset into it), or
  * the previous frame (not for a shot's first frame), whichever encodes smaller.
The frame is stored as the byte-wise XOR against the base (96x64 = 64 rows x 12 bytes = 768 bytes, row-major,
MSB = leftmost pixel), as runs: [skip][count][count literal bytes] ... where skip is a run of unchanged bytes
(0-255) and count (1-255) the changed bytes that follow; a frame ends with [skip][0]. Static frames are stored
the same way against a blank screen.

Per frame header: 1 byte = base (0 static, 1 previous) | (pan offset << 1) for panning shots: offset in pixels.

python3 examples/rickroll/encode.py [N ...] -> out/shots/rick.bin, prints a size table"""
import os, sys
import numpy as np

W, H, RB = 96, 64, 12


PLANES = False


def pack(b):
    """bool (64, w) -> bytes, MSB first. With PLANES: each 16-pixel pair of bytes is rewritten as the byte of its
    even pixels then the byte of its odd pixels, so a 50% checker becomes runs of 0xFF / 0x00."""
    b = b.astype(np.uint8)
    if PLANES:
        w = (b.shape[1] + 15) // 16 * 16; b = np.pad(b, ((0, 0), (0, w - b.shape[1])))
        g = b.reshape(b.shape[0], -1, 8, 2)                                 # (row, pair, 8, even/odd)
        return np.packbits(g.transpose(0, 1, 3, 2).reshape(b.shape[0], -1), axis=1)
    return np.packbits(b, axis=1)


def runs(diff):
    """XOR byte stream -> skip/count/literal tokens (bytes)."""
    out = bytearray(); i = 0; n = len(diff)
    while True:
        s = 0
        while i < n and diff[i] == 0 and s < 255: i += 1; s += 1
        if i >= n: out += bytes([s, 0]); return bytes(out)
        j = i
        while j < n and j - i < 255:
            if diff[j] == 0 and (j + 1 >= n or diff[j + 1] == 0) and (j + 2 >= n or diff[j + 2] == 0): break   # 3 zeros: cheaper to skip
            j += 1
        out += bytes([s, j - i]) + bytes(diff[i:j]); i = j


def static_of(frames, offs=None, width=W):
    """The shot's static frame: each pixel's most common value over the shot (placed at the pan offsets)."""
    acc = np.zeros((H, width)); cnt = np.zeros((H, width))
    for k, f in enumerate(frames):
        x = 0 if offs is None else offs[k]
        acc[:, x:x + W] += f; cnt[:, x:x + W] += 1
    return acc / np.maximum(cnt, 1) > 0.5


def pano_offsets(n, count):
    p = f"out/layers/pano{n}_2x.npz"
    if not os.path.exists(p): return None
    x = np.load(p)["x"]; return np.round(x / 8).astype(int)[:count]


STATICS = []                                                             # (image, shot) already stored


def encode_static(st, n):
    """A static frame: identical to an earlier one -> a 2-byte reference; else the XOR against the best earlier
    static of the same width (or a blank screen) as runs. Header: [ref shot or 255][width in bytes]."""
    for im, m in STATICS:
        if im.shape == st.shape and (im == st).all(): return bytes([m, 0]), m
    chk = np.indices(st.shape).sum(0) % 2 == 0
    cand = [(255, runs(pack(st).ravel())), (254, runs(np.bitwise_xor(pack(st), pack(chk)).ravel()))]   # 254: vs a 50% checker
    for im, m in STATICS:
        if im.shape == st.shape: cand.append((m, runs(np.bitwise_xor(pack(st), pack(im)).ravel())))
    ref, blob = min(cand, key=lambda c: len(c[1])); STATICS.append((st, n))
    return bytes([ref, (st.shape[1] + 7) // 8]) + blob, ref


def encode_shot(n):
    fr = np.load(f"out/shots/s{n:02d}-comp.npy")
    offs = pano_offsets(n, len(fr)); fr = fr[::STEP]
    if offs is not None: offs = offs[::STEP]
    offs = offs if offs is None else offs; width = W if offs is None else W + int(offs.max())
    bgp = f"out/shots/s{n:02d}-bg.npy"
    st = np.load(bgp).astype(bool) if os.path.exists(bgp) else static_of(fr, offs, width)   # the real background layer
    if offs is not None: offs = np.clip(offs, 0, st.shape[1] - W)
    sblob, ref = encode_static(st, n)
    out = bytearray(sblob)
    stats = dict(static=len(sblob), ref=ref, frames=[], base=[])
    prev = None
    for k, f in enumerate(fr):
        x = 0 if offs is None else int(offs[k])
        base_s = st[:, x:x + W]
        cand = [(0, runs(np.bitwise_xor(pack(f), pack(base_s)).ravel()))]
        if prev is not None: cand.append((1, runs(np.bitwise_xor(pack(f), pack(prev)).ravel())))
        b, blob = min(cand, key=lambda c: len(c[1]))
        out += bytes([b | (x << 1)]) + blob
        stats["frames"].append(len(blob) + 1); stats["base"].append(b); prev = f
    return bytes(out), stats


STEP = 1                                                                 # keep every STEP-th frame (2 = 6.25 fps)

if __name__ == "__main__":
    if "--planes" in sys.argv: PLANES = True; sys.argv.remove("--planes")
    if "--step" in sys.argv: k = sys.argv.index("--step"); STEP = int(sys.argv[k + 1]); del sys.argv[k:k + 2]
    shots = [int(a) for a in sys.argv[1:]] or [n for n in range(1, 40) if os.path.exists(f"out/shots/s{n:02d}-comp.npy")]
    allb = bytearray(); tot_frames = 0
    print("shot frames  static(ref)  frames-total  avg/frame  prev-based")
    for n in shots:
        b, s = encode_shot(n); allb += b; tot_frames += len(s["frames"])
        r = "" if s["ref"] == 255 else "(chk)" if s["ref"] == 254 else f"(={s['ref']})"
        print(f"{n:4d} {len(s['frames']):6d} {s['static']:6d}{r:6s} {sum(s['frames']):13d} {sum(s['frames']) / len(s['frames']):10.0f} "
              f"{sum(s['base']):5d}/{len(s['base'])}")
    open(f"out/shots/rick{'' if STEP == 1 else f'-step{STEP}'}.bin", "wb").write(allb)
    print(f"total {len(allb)} bytes for {tot_frames} frames ({len(allb) / tot_frames:.0f} B/frame); raw would be {tot_frames * 768}")
