# Space engine for the NM-320

An original wireframe space-flight engine for the Casio fx-7000G / FX-8000G, built to
see whether the core of an early-1980s 3D space game can run on this very different
8-bit CPU. `PLAN.md` has the plan and lists which techniques were learned from where.

## Milestone 1: the maths kernel

`kernel.py` builds and checks the kernel: it generates NM-320 code and runs it on the
emulator. The code loops over test cases stored in ROM and writes its answers to RAM.
The script then checks every answer against Python and times the loop.

```bash
python3 examples/space/kernel.py
```

| Routine | What it computes | Cases | Exact | Cycles | Time at ~0.91 MHz |
|---|---|---|---|---|---|
| `mul` | signed 8 × 8 → 16 | 120 | yes | ~285 | 315 µs |
| `mul`, biased inputs | the same, inputs stored as value+128 | 120 | yes | ~235 | 260 µs |
| `dot3`, biased inputs | 16-bit dot product of two signed 3-vectors | 62 | yes | ~790 | 870 µs |
| `recip` | 1/z for z = 128…32767, as an 8-bit mantissa and a shift | 66 | yes | ~555 (with up to 7 shifts) | 610 µs |

The cycle figures leave out the test loop's own cost, about 64 cycles per case. `recip`
is exact against its definition, and its relative error against the true 1/z is at most
0.55%.

### How the multiply works

The multiply uses quarter squares: a·b = ⌊(a+b)²/4⌋ − ⌊(a−b)²/4⌋. The inputs are
biased by 128, so both table indices come straight out of 8-bit arithmetic with no sign
handling:

- a′+b′ gives the index for (a+b), with the carry as bit 8;
- a′−b′+256 gives the index for (a−b), with "no borrow" as bit 8.

The table holds 512 16-bit entries in 1 KB of external ROM. Ship models in ROM and the
orientation matrix in RAM can be stored biased, which is where the faster variant comes
from.

### What the profile shows

Almost every NM-320 instruction here costs about 10 cycles. A register-offset table read
costs 18. The two table lookups (page select, then low and high bytes) are about
two-thirds of the multiply. A branch-free page select worked out on paper comes to
about the same cost, so the multiply stays as it is for now.

### Against the 6502

A 2 MHz 6502 does a shift-and-add 8 × 8 multiply in very roughly 60–75 µs. With log
tables, as the more advanced versions of that era's space games used, it takes about
20–30 µs. Our multiply takes about 260 µs, so it is **about 4–10× slower per multiply**.
Most of that gap is the clock: the NM-320 runs at about 0.91 MHz here against the
6502's 2 MHz.

The plan's budget of ~175 multiplies per ship would take about 45 ms per ship. That
would allow roughly 15–20 fps for one ship with nothing else, and too little for several
ships. So milestone 2 has to multiply less, not faster.

### Speed-up for milestone 2: product palettes

A ship model uses only a handful of distinct coordinate values, for example ±8, ±16,
±24 and ±40. So once per frame, for each of the 9 matrix entries, we can compute its
product with each value in the model's coordinate palette.

- That costs 9 × (palette size) multiplies per ship, whatever its vertex count.
- Each vertex is then 9 table reads and 6 additions, with no multiplies.
- For a 12-vertex ship with a 4-value palette (the sign is free), that is 36 multiplies
  instead of 108.

This trick only works because the ship designs are our own: we can choose their
coordinates.
