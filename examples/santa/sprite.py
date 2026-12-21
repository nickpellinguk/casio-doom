"""Santa on a skidoo, seen from behind: '#' black, '.' white, ' ' see-through."""
import numpy as np

SANTA = [
    "         ##          ",
    "        #..#         ",
    "        #..#         ",
    "         ##          ",
    "         ##          ",
    "        ####         ",
    "       ######        ",
    "      ########       ",
    "     #........#      ",
    "     #........#      ",
    "   ###.######.###    ",
    "  #..#########..##   ",
    " #...##########...#  ",
    " #...##########...#  ",
    " #..############..#  ",
    "  ##....######....#  ",
    "  #################  ",
    " #.####.......####.# ",
    "#..#.#.........#.#..#",
    "#####...........#####",
    "##.##############.###",
    " ...             ... ",
]
W = max(len(r) for r in SANTA)

def mask(rows):
    rows = [r.ljust(W) for r in rows]
    ink = np.array([[c == "#" for c in r] for r in rows], np.uint8)
    solid = np.array([[c != " " for c in r] for r in rows], bool)
    return ink, solid

INK, SOLID = mask(SANTA)
