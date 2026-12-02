"""External-ROM layout shared by the native builds (doom/, frak/).

rom1 holds the Casio firmware. Only a few pieces of it run on the way to the idle-loop hook at
$7138, so the rest is blanked and reused: rom1 offsets $3000-$38FF and $4000-$7FFF, less KEEP.
CPU $0000-$3FFF reads rom1 directly; CPU $8000-$BFFF is rom1 offset - $4000. Code runs from either.
"""
KEEP = [(0x5FD0, 0x6000), (0x6070, 0x60A0), (0x7120, 0x7140)]      # rom1 offsets, with a margin
WIPE = [(0x3000, 0x3900), (0x4000, 0x8000)]


def rom_offset(cpu):
    assert cpu < 0x4000 or 0x8000 <= cpu < 0xC000, hex(cpu)
    return cpu if cpu < 0x4000 else cpu - 0x4000


def high_free():
    """CPU ranges of the freed $8000-$BFFF window (around the kept firmware)."""
    out, lo = [], 0x4000
    for k0, k1 in KEEP:
        if k0 > lo: out.append((lo + 0x4000, k0 + 0x4000))
        lo = k1
    return out + [(lo + 0x4000, 0xC000)]


def wipe(rom1):
    for lo, hi in WIPE:
        for o in range(lo, hi):
            if not any(a <= o < b for a, b in KEEP): rom1[o] = 0xFF


def place(rom1, blobs):
    """Write (cpu address, bytes) blobs into blanked rom1, checking overlaps and kept firmware."""
    used = []
    for cpu, b in blobs:
        adr = rom_offset(cpu)
        assert not any(adr < k1 and adr + len(b) > k0 for k0, k1 in KEEP), f"{cpu:04X} overlaps kept firmware"
        assert not any(adr < u1 and adr + len(b) > u0 for u0, u1 in used), f"{cpu:04X} overlaps"
        assert all(x == 0xFF for x in rom1[adr:adr + len(b)]), hex(cpu)
        used.append((adr, adr + len(b))); rom1[adr:adr + len(b)] = b
