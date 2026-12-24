"""Bauble Blast's backdrops, one per round in turn: a Christmas tree, Santa (waist up), a snowman, a wreath,
crackers, a present and a candle.

Each is a 96 x 64 one-bit PNG in art/ (rows 8-59 only: band 0 holds the counters, the floor starts at row 60), made
with the CLD converter (examples/onebit/cld_reduce.py): the tree and the Santa from Pixabay pictures (the tree cut
out of its background, the Santa's transparency on white), the rest from clipart.py's painted pictures.
"""
import os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["tree", "santa", "snowman", "wreath", "crackers", "present", "candle"]
ARTS = [np.array(Image.open(os.path.join(HERE, "art", n + ".png")).convert("L")) < 128 for n in NAMES]
for a in ARTS:
    a[:8] = False; a[60:] = False
