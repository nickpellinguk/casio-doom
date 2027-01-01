"""Circles up to radius 31, outline and XOR-fill: the integer model the native code mirrors.

Per radius r (0..31) and row offset dy (0..r) the ROM holds the row's half-width w = W[r][dy] (the midpoint
circle's furthest pixel on that row) and its outline runs: right [w - lenR + 1, w], left [-w, -w + lenL - 1].
Outline: the runs are XORed on rows cy - dy and cy + dy (once for dy = 0); this is the midpoint (Bresenham)
circle exactly, each pixel once. Fill: rows cy -+ dy get edge toggles at max(cx - w, 0) and cx + w + 1; the
running XOR along each row, as the frame goes to the LCD, turns them into the disc [-w, w].
"""
import numpy as np

W, H, RMAX = 96, 64, 31


def midpoint(r):
    s = set(); x, y, d = 0, r, 1 - r
    while x <= y:
        for a, b in ((x, y), (y, x)):
            for sa in (1, -1):
                for sb in (1, -1): s.add((sa*a, sb*b))
        if d < 0: d += 2*x + 3
        else: d += 2*(x - y) + 5; y -= 1
        x += 1
    return s


def rows(r):
    """[(w, lenR, lenL)] for dy = 0..r."""
    pts = midpoint(r)
    w = [max(x for x, y in pts if y == dy) for dy in range(r + 1)]
    out = []
    for dy in range(r + 1):
        if dy < r:
            n = w[dy] - min(w[dy + 1] + 1, w[dy]) + 1
            out.append((w[dy], n, n))
        else:
            out.append((w[dy], w[dy], w[dy] + 1))      # the top row: right 1..w, left -w..0
    return out


ROWS = [rows(r) for r in range(RMAX + 1)]


def outline(img, cx, cy, r):
    for dy, (w, nr, nl) in enumerate(ROWS[r]):
        for y in ({cy - dy, cy + dy}):
            if not 0 <= y < img.shape[0]: continue
            for x in list(range(cx + w - nr + 1, cx + w + 1)) + list(range(cx - w, cx - w + nl)):
                if 0 <= x < img.shape[1]: img[y, x] ^= 1
    return img


def fill_edges(ed, cx, cy, r):
    for dy, (w, _, _) in enumerate(ROWS[r]):
        for y in ({cy - dy, cy + dy}):
            if not 0 <= y < ed.shape[0]: continue
            ed[y, max(cx - w, 0)] ^= 1
            if cx + w + 1 < ed.shape[1]: ed[y, cx + w + 1] ^= 1
    return ed


def run_xor(ed): return np.bitwise_xor.accumulate(ed, axis=1)


def check():
    for r in range(RMAX + 1):
        img = outline(np.zeros((100, 100), np.uint8), 50, 50, r)
        want = np.zeros_like(img)
        for x, y in midpoint(r): want[50 + y, 50 + x] = 1
        assert (img == want).all(), r
        disc = run_xor(fill_edges(np.zeros((100, 100), np.uint8), 50, 50, r))
        for dy, (w, _, _) in enumerate(ROWS[r]):
            for y in (50 - dy, 50 + dy):
                assert disc[y, 50 - w:51 + w].all() and disc[y].sum() == 2*w + 1, (r, dy)
        assert disc.sum() == sum(2*w + 1 for w, _, _ in ROWS[r]) * 2 - (2*ROWS[r][0][0] + 1)
    print(f"radius 0..{RMAX}: outlines are the midpoint circles, each pixel once; fills are the discs; "
          f"row table {sum(len(x) for x in ROWS)} rows")


if __name__ == "__main__":
    check()
