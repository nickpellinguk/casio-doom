#!/usr/bin/env python3
"""Glass hand: a solid glass right hand closes into a fist and opens again, native.

Only the closing is stored (T frames, as byte changes against the empty
checkered wall); the opening plays the same frames backwards, and the open hand
and the fist are held for a moment by repeating frames in the frame table.

    python3 examples/glass/hand.py [--gif out.gif]     build out/rom-hand, check frames
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import anim as A
import hand_model as M

T = 24                                   # closing frames (open .. fist)
HOLD = 6                                 # frames held at each end
SEQ = [0] * HOLD + list(range(T)) + [T - 1] * HOLD + list(range(T - 2, 0, -1))

A.MATERIAL = "hand"
A.N = len(SEQ)
A.CHECKS = (0, 6, 12, 20, 29, 33, 40, 50, len(SEQ) - 1, len(SEQ) + 8)


def source(k):
    return SEQ[k % len(SEQ)], 0


_cache = {}
def pictures():
    if not _cache:
        black = lambda img: np.vstack([1 - img, np.zeros((1, 96), np.uint8)])   # 64x96, 1 = black
        stored = [black(M.render(k / (T - 1))) for k in range(T)]
        _cache['bg'] = black(M.render(None))
        _cache['fr'] = [stored[s] for s in SEQ]
    return _cache['bg'], _cache['fr']


A.source, A.pictures = source, pictures

if __name__ == "__main__":
    A.main()
