#!/usr/bin/env python3
"""The player's hand and pistol: original 8-row art drawn every frame into band 6 (rows 48..55),
centred above the panel. '#' dark, 'o' light (the outline that keeps it readable on dark floor),
' ' transparent. In software: per 8-column chunk, bitmap = (bitmap & ~opaque) | dark, with runs."""
import zfix as M

ART = ["      o#o      ",
       "     o###o     ",
       "     o#o#o     ",
       "    o##o##o    ",
       "   o#######o   ",
       "  o##o###o##o  ",
       " o##o#####o##o ",
       "o###o#####o###o"]
X0 = 40                                       # the first column (the view is 95 wide: centred on 47)
NCH = 2                                       # 8-column chunks (16 >= 15 columns)


def chunks():
    """Per chunk: 8 bytes ~opaque (AND) then 8 bytes dark (OR), LCD byte order."""
    out = b""
    for c in range(NCH):
        keep, dark = [], []
        for x in range(8 * c, 8 * c + 8):
            col = [ART[r][x] if x < len(ART[r]) else " " for r in range(8)]
            keep.append(~M.lcd_bits(sum(1 << r for r in range(8) if col[r] != " ")) & 0xFF)
            dark.append(M.lcd_bits(sum(1 << r for r in range(8) if col[r] == "#")))
        out += bytes(keep) + bytes(dark)
    return out


def apply(rows):
    """rows: the 56 view rows (lists of 0/1, 1 = dark) -> the gun drawn over band 6, in place."""
    for r, line in enumerate(ART):
        for i, ch in enumerate(line):
            if ch != " " and X0 + i < len(rows[48 + r]): rows[48 + r][X0 + i] = 1 if ch == "#" else 0


def emit(a, adr, bm6):
    """Native: the gun into the band-6 bitmap page (column x at bm6 + 1 + x). Bank 0 $00-$0F, bank 1 $48-$4F."""
    a.ldw(0, adr)
    for c in range(NCH):
        a.ldm(0x00, 0x07, ireg=0, bank1=False); a.ldm(0x08, 0x0F, ireg=0, bank1=False)
        a.ldw(1, bm6 + 1 + X0 + 8 * c); a.ldm(0x48, 0x4F, ireg=1)
        a.andm(0x48, 0x00, 8); a.orm(0x48, 0x08, 8)
        a.ldw(2, bm6 + X0 + 8 * c); a.stm(0x48, 0x4F, ireg=2)
