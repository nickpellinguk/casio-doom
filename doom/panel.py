#!/usr/bin/env python3
"""The status panel: LCD rows 56..62 (the bottom band, 7 visible rows), drawn once at start.

Placeholder layout (original art), Doom-style: AMMO | HEALTH% | face | ARMOUR%, separated by
vertical rules under a rule across the top. Digits are 3 x 5. panel_rows() gives the pixels
(1 = dark, 7 rows x 96 columns); panel_bytes() the band in LCD byte order (row 7 of the band is
off screen and left clear)."""
import zfix as M

FONT = {                                      # 3 x 5, rows top to bottom, bit 2 = left
    "0": [7, 5, 5, 5, 7], "1": [2, 6, 2, 2, 7], "2": [7, 1, 7, 4, 7], "3": [7, 1, 3, 1, 7], "4": [5, 5, 7, 1, 1],
    "5": [7, 4, 7, 1, 7], "6": [7, 4, 7, 5, 7], "7": [7, 1, 1, 2, 2], "8": [7, 5, 7, 5, 7], "9": [7, 5, 7, 1, 7],
    "%": [5, 1, 2, 4, 5], " ": [0, 0, 0, 0, 0],
}
FACE = ["..####..",                           # 8 x 6: a plain original face (eyes, nose, mouth)
        ".#....#.",
        "#.#..#.#",
        "#...#..#",
        ".#.##.#.",
        "..####.."]
W = 96


def panel_rows(ammo=50, health=100, armour=100):
    px = [[0] * W for _ in range(7)]
    for x in range(W): px[0][x] = 1                                   # rule across the top
    def text(s, x0, y0=2):
        for c in s:
            for r, bits in enumerate(FONT[c]):
                for k in range(3):
                    if bits >> (2 - k) & 1: px[y0 + r][x0 + k] = 1
            x0 += 4
    def vrule(x):
        for y in range(7): px[y][x] = 1
    text(f"{ammo:3d}", 4)
    vrule(19)
    text(f"{health:3d}%", 24)
    vrule(42)
    for r, line in enumerate(FACE):
        for k, ch in enumerate(line):
            if ch == "#": px[1 + r][44 + k] = 1
    vrule(53)
    text(f"{armour:3d}%", 58)
    vrule(76)
    return px


def panel_bytes(**kw):
    px = panel_rows(**kw)
    return bytes(M.lcd_bits(sum(1 << r for r in range(7) if px[r][x])) for x in range(W))


if __name__ == "__main__":
    for row in panel_rows(): print("".join("#" if v else "." for v in row))
