# Possible wall savings (parked)

Measured, then reverted, to keep the profile readable while the larger wall changes are found.

## Cast setup (CASTX), about 115 cycles per cast
- Offset 10*x to the column record by two page-safe tables (X10 lo/hi), not shifts and an add.
- Two copies of the cast body, A/B roles exchanged for the second half-turn (KVIEW & 4),
  instead of swapping the record fields on every cast.
- Setup per cast 601 -> 485 cycles; frame mean 330.2k -> 327.1k over the 18 test frames. Exact.
- Was commit 5914c47 (reverted).

## Height lookup by e >> 3
- A 256-byte height table indexed by e >> 3 (nibble shift + bit shift), not 1K by e >> 1.
- Saves 768 bytes of ROM, but only ~14 cycles per frame while e stays 16-bit; a fully 8-bit e
  (per-face 8-bit distance, per-column constant) would be needed for speed.
- Was commit cfbd33c (reverted).
