"""ELIZA's terminal on the fx-7000G: font, screen layout, keys, and a Python model of the screen.

The screen is a 24 x 10 grid of 4 x 6 cells holding 3 x 5 glyphs (an original font), text row r
at pixel rows 6r + 2 .. 6r + 6. Rows 0-7 are the transcript, rows 8-9 the line being typed.
GRID holds glyph offsets, 4 (c - 32). Each LCD band (8 pixel rows) is built from at most two text
rows: per cell, 4 bytes from GT[d1] at the first row's glyph OR 4 bytes from GT[d2] at the
second's, where GT[d] is every glyph's column bytes placed d rows into the band.
"""
import numpy as np

FONT_SRC = {
    " ": "... ... ... ... ...", "!": ".#. .#. .#. ... .#.", "'": ".#. .#. ... ... ...",
    ",": "... ... ... .#. #..", "-": "... ... ### ... ...", ".": "... ... ... ... .#.",
    "?": "##. ..# .#. ... .#.", ">": "#.. .#. ..# .#. #..", "_": "... ... ... ... ###",
    "0": "### #.# #.# #.# ###", "1": ".#. ##. .#. .#. ###", "2": "##. ..# .#. #.. ###",
    "3": "##. ..# .#. ..# ##.", "4": "#.# #.# ### ..# ..#", "5": "### #.. ##. ..# ##.",
    "6": ".## #.. ### #.# ###", "7": "### ..# .#. .#. .#.", "8": "### #.# ### #.# ###",
    "9": "### #.# ### ..# ##.",
    "A": ".#. #.# ### #.# #.#", "B": "##. #.# ##. #.# ##.", "C": ".## #.. #.. #.. .##",
    "D": "##. #.# #.# #.# ##.", "E": "### #.. ##. #.. ###", "F": "### #.. ##. #.. #..",
    "G": ".## #.. #.# #.# .##", "H": "#.# #.# ### #.# #.#", "I": "### .#. .#. .#. ###",
    "J": "..# ..# ..# #.# .#.", "K": "#.# #.# ##. #.# #.#", "L": "#.. #.. #.. #.. ###",
    "M": "#.# ### ### #.# #.#", "N": "##. #.# #.# #.# #.#", "O": ".#. #.# #.# #.# .#.",
    "P": "##. #.# ##. #.. #..", "Q": ".#. #.# #.# ##. .##", "R": "##. #.# ##. #.# #.#",
    "S": ".## #.. .#. ..# ##.", "T": "### .#. .#. .#. .#.", "U": "#.# #.# #.# #.# ###",
    "V": "#.# #.# #.# #.# .#.", "W": "#.# #.# ### ### #.#", "X": "#.# #.# .#. #.# #.#",
    "Y": "#.# #.# .#. .#. .#.", "Z": "### ..# .#. #.. ###",
}
COLS, ROWS, TROWS = 24, 10, 8          # grid; transcript rows
INMAX, INSHOW = 100, 45                # longest line; characters of it shown after "> "
BIT = [8 >> r if r < 4 else 0x80 >> (r - 4) for r in range(8)]
Y0 = [6 * r + 2 for r in range(ROWS)]


def glyph_cols(c):
    """Column bit patterns (bit k = row k), 4 columns (the last blank)."""
    rows = FONT_SRC.get(c, FONT_SRC["?"]).split()
    return [sum(1 << k for k in range(5) if rows[k][x] == "#") for x in range(3)] + [0]


def gt_table(d):
    """Glyph offset 4 (c - 32) + column -> LCD byte, the glyph's top d rows into the band."""
    out = bytearray(256)
    for g in range(64):
        cols = glyph_cols(chr(32 + g))
        for x in range(4):
            v = 0
            for k in range(5):
                if cols[x] >> k & 1 and 0 <= d + k < 8: v |= BIT[d + k]
            out[4 * g + x] = v
    return bytes(out)


def bands():
    """Per LCD band: [(row, d)] for the one or two text rows that reach into it."""
    out = []
    for b in range(8):
        out.append([(r, Y0[r] - 8 * b) for r in range(ROWS) if Y0[r] <= 8 * b + 7 and Y0[r] + 4 >= 8 * b])
        assert 1 <= len(out[-1]) <= 2
    return out


DS = sorted({d for bl in bands() for _, d in bl})          # the GT tables needed


# ---------------------------------------------------------------- keys

KEYTAB = [  # keyboard.pas: code -> (KO, KI)
    (0x42, 0x01), (0x42, 0x02), (0x50, 0x04), (0x44, 0x08), (0x44, 0x10), (0x42, 0x04), (0x44, 0x01),
    (0x44, 0x02), (0x44, 0x04), (0x44, 0x20), (0x44, 0x40), (0x44, 0x80), (0x50, 0x01), (0x50, 0x02),
    (0x50, 0x08), (0x50, 0x10), (0x50, 0x20), (0x50, 0x40), (0x60, 0x02), (0x60, 0x04), (0x60, 0x08),
    (0x60, 0x10), (0x60, 0x20), (0x50, 0x80), (0x60, 0x01), (0x84, 0x08), (0x84, 0x10), (0x84, 0x20),
    (0x60, 0x40), (0x60, 0x80), (0x81, 0x01), (0x81, 0x02), (0x81, 0x04), (0x84, 0x40), (0x41, 0x01),
    (0x81, 0x08), (0x81, 0x10), (0x81, 0x20), (0x81, 0x40), (0x81, 0x80), (0x82, 0x01), (0x82, 0x02),
    (0x82, 0x04), (0x82, 0x40), (0x82, 0x80), (0x82, 0x08), (0x82, 0x10), (0x82, 0x20), (0x84, 0x80),
    (0x42, 0x08)]
STROBES = [0x41, 0x42, 0x44, 0x50, 0x60, 0x81, 0x82, 0x84]
K_SHIFT, K_DEL, K_AC, K_EXE = 1, 8, 12, 13
LETTERS = "ABCDEFGHIJKLMNOaaPQRSTUVWXYZ"    # after ALPHA on the calculator: codes 19 .. 46


def key_char(code):
    """What a key types here (letters need no ALPHA): a character, or a K_ code, or 0."""
    if 19 <= code <= 46 and LETTERS[code - 19] != "a": return ord(LETTERS[code - 19])
    return {34: K_DEL, 35: K_AC, 50: K_EXE, 49: 32, 47: 46, 48: 44, 13: 39}.get(code, 0)


def kmap():
    """Per (strobe index, KI bit): the key's character or code."""
    out = bytearray(64)
    for code, (ko, ki) in enumerate(KEYTAB, 1):
        if ko in STROBES: out[STROBES.index(ko) * 8 + ki.bit_length() - 1] = key_char(code)
    return bytes(out)


# ---------------------------------------------------------------- the screen model

class Term:
    def __init__(self):
        self.grid = [[" "] * COLS for _ in range(ROWS)]
        self.line = ""

    def scroll(self):
        self.grid[:TROWS] = self.grid[1:TROWS] + [[" "] * COLS]

    def say(self, text):
        """A message on a new transcript line, word-wrapped."""
        self.scroll(); col = 0
        for w in text.split():
            if col and col + 1 + len(w) > COLS: self.scroll(); col = 0
            elif col: col += 1
            for c in w:
                if col == COLS: self.scroll(); col = 0
                self.grid[TROWS - 1][col] = c; col += 1

    def input_rows(self):
        shown = self.line[-INSHOW:] if len(self.line) > INSHOW else self.line
        s = ("> " + shown + "_").ljust(2 * COLS)
        self.grid[TROWS] = list(s[:COLS]); self.grid[TROWS + 1] = list(s[COLS:])

    def image(self):
        self.input_rows()
        img = np.zeros((64, 96), np.uint8)
        for r in range(ROWS):
            for c in range(COLS):
                for x, col in enumerate(glyph_cols(self.grid[r][c])):
                    for k in range(5):
                        if col >> k & 1: img[Y0[r] + k, 4 * c + x] = 1
        return img
