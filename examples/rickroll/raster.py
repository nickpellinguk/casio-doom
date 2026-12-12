#!/usr/bin/env python3
"""Draw measured shapes onto the 96 x 64 screen. One place for the rules:
  fill(polys)       polygons (2x px) -> screen mask, sub-pixel exact, holes cut out
  clean(mask, n)    drop specks: parts smaller than n screen px
  ring(mask)        the 1-px ring just outside a mask
  patterns          screen-aligned: CHECK (50%), knight (20%, or graded from an amount 0..1)"""
import numpy as np, cv2

W, H, F, SH = 96, 64, 8, 4                        # screen, 2x px per screen px, fixed-point bits
yy, xx = np.indices((H, W))
CHECK = (xx + yy) % 2 == 0
KNIGHT = (xx + 2 * yy) % 5 == 0
_u, _v = (2 * xx - yy) // 5, (xx + 2 * yy) // 5
KRANK = np.where(KNIGHT, np.array([[0, 2], [3, 1]])[_u % 2, _v % 2], 99)
ONE = np.ones((3, 3), np.uint8)


def fill(polys):
    m = np.zeros((H, W), np.uint8)
    for p, hole in sorted(polys, key=lambda ph: ph[1]):          # outers first, then holes
        pts = np.round((p / F - 0.5) * (1 << SH)).astype(np.int32)  # pixel centres
        cv2.fillPoly(m, [pts], 0 if hole else 1, shift=SH)
    return m > 0


def clean(mask, n=3):
    k, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    keep = np.zeros(k, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= n
    return keep[lab]


def ring(mask, avoid=None):
    r = cv2.dilate(mask.astype(np.uint8), ONE).astype(bool) & ~mask
    return r if avoid is None else r & ~avoid


def knight(a):
    """Graded knight's pattern for amount a (0..1): 5% .. 20%."""
    return (KRANK < 99) & (a > (KRANK + 0.5) / 4)
