#!/usr/bin/env python3
"""The stellar demo's recording: model.py's frames as a stream of point and edge changes.

The player keeps 128 point slots (4 bytes each: x, 0, y, 0, as the edge walker takes an end) and a
list of up to 255 edges (two bytes each: 2 slot a, plus 1 for a double edge, then 2 slot b). A frame is:
  per half of the slots (0-63, then 64-127): 8 bytes, a mask of its slots that change (its first
            slot in the top bit of the first byte); then per set slot: 1sss dddd = a delta
            (dx = sss - 4, dy = dddd - 8), else x, y absolute;
  k bytes   a mask over the last frame's edges (k = ceil(edges / 8)): the ones kept, in order;
  1 byte    n, the new edges; then n edges, appended.
Slots are given to point names as they appear and freed when they go. The loop: frames 0 .. NF - 1
from an empty start, then frame 0 again (all its edges new, its points in frame 0's slots), so
the player goes on with frame 1.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model as M

NSLOT = 128


def slots_for(frames):
    """Per frame: {name: slot}."""
    out, cur = [], {}
    for pts, _ in frames:
        cur = {k: s for k, s in cur.items() if k in pts}
        free = sorted(set(range(NSLOT)) - set(cur.values()))
        for k in sorted(pts, key=str):
            if k not in cur: cur[k] = free.pop(0)
        out.append(dict(cur))
    return out


def encode(frames):
    """-> blobs: frames 0 .. NF - 1, then frame 0 again."""
    sl = slots_for(frames)
    order = list(range(len(frames))) + [0]
    val, prev_edges, blobs = [None] * NSLOT, [], []
    for n, i in enumerate(order):
        pts, edges = frames[i]; s = sl[i]
        mask, body = [0] * 16, [bytearray(), bytearray()]   # per half of the slots
        for k, slot in sorted(s.items(), key=lambda t: t[1]):
            x, y = pts[k]
            if val[slot] == (x, y): continue
            mask[slot >> 3] |= 0x80 >> (slot & 7)
        for slot in range(NSLOT):
            if not mask[slot >> 3] & (0x80 >> (slot & 7)): continue
            k = next(k for k, v in s.items() if v == slot); x, y = pts[k]
            if val[slot] is not None and -4 <= x - val[slot][0] <= 3 and -8 <= y - val[slot][1] <= 7:
                body[slot >> 6].append(0x80 | (x - val[slot][0] + 4) << 4 | (y - val[slot][1] + 8))
            else: body[slot >> 6] += bytes([x, y])
            val[slot] = (x, y)
        edges = [e for e in edges if e[2] == M.DOUBLE or pts[e[0]][1] != pts[e[1]][1]]   # a level boundary toggles nothing
        es = [(2 * s[a] | (1 if st == M.DOUBLE else 0), 2 * s[b]) for a, b, st in edges]
        keep = set(es) if n < len(frames) else set()       # the loop's frame 0: every edge new, in order
        km = bytearray((len(prev_edges) + 7) // 8); kept = []
        for j, e in enumerate(prev_edges):
            if e in keep and e not in kept: km[j >> 3] |= 0x80 >> (j & 7); kept.append(e)
        new = [e for e in es if e not in kept]
        assert len(kept) + len(new) <= 255
        blobs.append(bytes(mask[:8]) + body[0] + bytes(mask[8:]) + body[1] + bytes(km) + bytes([len(new)]) + b"".join(bytes(e) for e in new))
        prev_edges = kept + new
    return blobs


def decode(blobs, loop_to=1):
    """The player's arithmetic: per blob, ({slot: (x, y)}, [(slot a, slot b, style)]), as it draws."""
    val, edges, out = [(0, 0)] * NSLOT, [], []
    for d in blobs:
        p = 0
        for half in (0, 1):                            # 8 mask bytes, then that half's slots
            m = d[p:p + 8]; p += 8
            for slot in range(64 * half, 64 * half + 64):
                if m[(slot & 63) >> 3] & (0x80 >> (slot & 7)):
                    b = d[p]; p += 1
                    if b & 0x80: val[slot] = (val[slot][0] + (b >> 4 & 7) - 4, val[slot][1] + (b & 15) - 8)
                    else: val[slot] = (b, d[p]); p += 1
        kept = []
        for j, e in enumerate(edges):
            if d[p + (j >> 3)] & (0x80 >> (j & 7)): kept.append(e)
        p += (len(edges) + 7) // 8
        n = d[p]; p += 1
        edges = kept + [(d[p + 2 * k], d[p + 2 * k + 1]) for k in range(n)]
        assert p + 2 * n == len(d)
        pts = dict(enumerate(val))
        out.append((pts, [(a >> 1, b >> 1, M.DOUBLE if a & 1 else M.SINGLE) for a, b in edges]))
    return out


if __name__ == "__main__":
    import numpy as np
    fr = M.frames()
    blobs = encode(fr)
    for i, (pts, ed) in enumerate(decode(blobs)):
        want = M.rasterise(*fr[i % len(fr)])
        assert (M.rasterise(pts, ed) == want).all(), i
    print(f"{len(fr)} frames: {sum(map(len, blobs))} bytes, {sum(map(len, blobs[:-1])) / len(fr):.0f} a frame "
          f"(max {max(map(len, blobs))}); slots used {max(max(s.values()) for s in slots_for(fr)) + 1}; "
          f"edges max {max(len(e) for _, e in fr)}; decode matches")
