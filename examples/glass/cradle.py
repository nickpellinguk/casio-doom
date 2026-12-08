#!/usr/bin/env python3
"""Newton's cradle: chrome balls click-clacking in a frame, native (the glass ball's player).

One cycle is the left ball swinging out and back, then the right one: the second
half is the first half mirrored, so only the left-hand swing is stored (as byte
changes against the scene at rest) and the player mirrors it for the right.

    python3 examples/glass/cradle.py [--gif out.gif]     build out/rom-cradle, check frames
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import anim as A
import cradle_model as M

T = 30                                   # frames per swing (out and back)
AMP = 0.5                                # swing amplitude (radians)

A.MATERIAL = "cradle"
A.N = 2 * T
A.CHECKS = (0, 1, 8, 15, 29, 30, 38, 45, 59, 61)


def angle(k):
    """The left ball's angle in frame k < T: out and back like a pendulum's half period."""
    return -AMP * math.sin(math.pi * k / T)


def source(k):
    return (k, 0) if k < T else (k - T, 1)


_cache = {}
def pictures():
    if not _cache:
        black = lambda img: np.vstack([1 - img, np.zeros((1, 96), np.uint8)])   # 64x96, 1 = black
        bg = black(M.render()); bg[:, 48:] = bg[:, 47::-1]
        fr = [black(M.render(angle(k), 0.0)) for k in range(T)]
        fr += [f[:, ::-1].copy() for f in fr]
        _cache['bg'], _cache['fr'] = bg, fr
    return _cache['bg'], _cache['fr']


A.source, A.pictures = source, pictures

if __name__ == "__main__":
    A.main()
