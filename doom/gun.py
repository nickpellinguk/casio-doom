#!/usr/bin/env python3
"""The player's hand and pistol: original 16-row art drawn every frame into bands 5 and 6 (rows 40..55),
just left of centre above the panel. '#' dark, 'o' light: a dark pistol with a lit rim on its top and left edges, held up by a light
hand with a dark outline that runs off the bottom edge;
' ' transparent. In software: per 8-column chunk, bitmap = (bitmap & ~opaque) | dark, with runs."""
import zfix as M

ART = ['        ooo      ',
       '       o###      ',
       '       o#o#      ',
       '       o###      ',
       '      o####      ',
       '      o#o##      ',
       '      o####      ',
       '     oo#####     ',
       '    #o#o####     ',
       '   #oo#oo###o#   ',
       '  #ooo####oo#o#  ',
       ' #oooo#oo#ooooo# ',
       ' #ooo#oooooooooo#',
       '#oooo#oooooooooo#',
       '#ooooo#ooooooooo#',
       '#oooooo#oooooooo#']   # pistol: dark, lit rim top and left; hand: light, dark outline
X0 = 38                                       # the first column (as the overlay: the grid at ~0.4 of the view)
NCH = 3                                       # 8-column chunks per band (24 >= 17 columns)
BANDS = (5, 6)


def chunks():
    """Per chunk: 8 bytes ~opaque (AND) then 8 bytes dark (OR), LCD byte order."""
    out = b""
    for b in BANDS:
      for c in range(NCH):
        keep, dark = [], []
        for x in range(8 * c, 8 * c + 8):
            col = [ART[8 * (b - BANDS[0]) + r][x] if x < len(ART[0]) else " " for r in range(8)]
            keep.append(~M.lcd_bits(sum(1 << r for r in range(8) if col[r] != " ")) & 0xFF)
            dark.append(M.lcd_bits(sum(1 << r for r in range(8) if col[r] == "#")))
        out += bytes(keep) + bytes(dark)
    return out


def apply(rows):
    """rows: the 56 view rows (lists of 0/1, 1 = dark) -> the gun drawn over band 6, in place."""
    for r, line in enumerate(ART):
        for i, ch in enumerate(line):
            if ch != " " and X0 + i < len(rows[8 * BANDS[0] + r]): rows[8 * BANDS[0] + r][X0 + i] = 1 if ch == "#" else 0


def emit(a, adr):
    """Native: the gun into the band 5 and 6 bitmap pages (column x at page + 1 + x). Bank 0 $00-$0F, bank 1 $48-$4F."""
    import native as N
    a.ldw(0, adr)
    for b in BANDS:
        for c in range(NCH):
            pg = (N.BM + b) << 8
            a.ldm(0x00, 0x07, ireg=0, bank1=False); a.ldm(0x08, 0x0F, ireg=0, bank1=False)
            a.ldw(1, pg + 1 + X0 + 8 * c); a.ldm(0x48, 0x4F, ireg=1)
            a.andm(0x48, 0x00, 8); a.orm(0x48, 0x08, 8)
            a.ldw(2, pg + X0 + 8 * c); a.stm(0x48, 0x4F, ireg=2)
