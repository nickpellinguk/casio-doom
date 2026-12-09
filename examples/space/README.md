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

## SIMD multiplies: four lanes in one register run

The NM-320's array instructions work through a run of up to 8 registers in one
instruction, at 6 + 4n cycles. A run of 8 registers holds **four 16-bit lanes**, so one
ROUM doubles four numbers and one ADM adds four. `simd.py` builds multiplies on that:

- **Shared multiplier.** Each lane holds a different value, and all four are multiplied
  by the same m, top bit first (Horner): acc = 2·acc + (lanes if this bit of m is set).
  The vertex transform always has this shape: one matrix entry times the same
  coordinate of four vertices.
- **A whole matrix row in one pass.** The three terms of a row share each shift:
  acc = 2·acc + Σⱼ (lane j if bit b of |mⱼ| is set). One pass gives x·m₀ + y·m₁ + z·m₂
  for four vertices.
- **No lane crosses into its neighbour.** Coordinates are stored as x+128 (0…255). A
  negative mⱼ flips lane j to its complement with one XRM, because
  m·x = |m|·(255−x′) − 127|m|. So lanes only ever grow, and stay below 32 768 before
  each shift (|m| ≤ 64 is a unit vector).
- **The constant left over** (128m or 127|m| per term) depends only on the row. It is
  worked out once per row per frame and subtracted at the end.

```bash
python3 examples/space/simd.py
```

| Pass | Multiplies | Cases | Exact | Cycles | Per multiply |
|---|---|---|---|---|---|
| `mul4`: one m × four values | 4 | 63 | yes | 654 | 164 |
| `row4`: one matrix row · four vertices | 12 | 63 | yes | 1295 | **108** |
| scalar quarter-square multiply (above) | 1 | 120 | yes | ~235 | 235 |

The row setup (|mⱼ|, signs, the constant) is done once per row per frame, not per
vertex, so its cost is spread across every vertex of every ship.

A 12-vertex ship needs 3 passes for each of the 3 rows, about 11.7 k cycles, against
25 k with the scalar multiply.

### Where the remaining time goes, and what comes next

In a `row4` pass:

| Part | Cycles |
|---|---|
| Testing 21 bits (BIT plus a jump) | ~420 |
| Adds (ADM, about half the bits) | ~380 |
| Shifts (ROUM) | ~230 |
| Clearing, the constant, flips | the rest |

Two ways to cut the bit tests:

- **Eight vertices per test.** Two accumulators of four lanes each share every bit
  test. That needs 48 bank-0 registers for lanes. Estimate: about 80 cycles per
  multiply.
- **Code generated per row.** NM-320 code can run from RAM. Once per row per frame,
  write out the straight-line ROUM/ADM sequence for that row's bits, with no tests and
  no jumps. Then call it once per batch. About 80 bytes of RAM per row. Estimate:
  about 60 cycles per multiply.

## The pass written into RAM

`gen.py` takes the bit tests out of the pass. NM-320 code can run from RAM, so once per
row per frame a generator walks the row's bits and writes the pass into RAM as
straight-line code:

- one clear, plus a carry clear;
- one ROUM per bit;
- one ADM for each set bit;
- four constant subtractions, then RTN.

Each batch of four vertices is then just a CAL into RAM.

To keep the generator cheap:

- **Both forms of the lanes are kept.** Each batch holds x′ and its complement, so a
  negative term needs no flip.
- **The sign is chosen once per row.** The ADM encodings for the two forms differ only
  in their middle byte, so the row setup keeps that byte in a register and the
  generator writes it with one store.
- **Bits are tested by shifting.** The generator shifts |mⱼ| left with BIU (4 cycles)
  and branches on the carry, instead of using BIT.

```bash
python3 examples/space/gen.py
```

| | Cycles | Per multiply |
|---|---|---|
| Pass (CAL into RAM), one row · four vertices | 695 | **58** |
| Generating a row's pass, once per row per frame | ~1000 | |
| Tests | 64 cases, all exact | |

The generated pass is at most 100 bytes of RAM per row.

| Way of doing the vertex transform | 12 vertices | 16 vertices |
|---|---|---|
| Scalar multiply | ~25 k | ~34 k |
| SIMD, bit tests in the pass | ~11.7 k | ~15.5 k |
| SIMD, pass written into RAM (generation included) | **~9.3 k** | **~11.4 k** |

Generating a row costs about the same as the time it saves in 1.7 passes. So it wins
from two batches (8 vertices) up, and the bigger the ship, the bigger the win.

## General-purpose SIMD multiply by nibble

**This is the maths starting point for the engine.** `nibble.py` multiplies a run of
four 16-bit lanes by any 8-bit m, signed or unsigned. The lanes may be signed, and
nothing is tied to a vector size or an angle range.

### Lanes as one big integer

A run of 8 registers is one 64-bit number, N = x₀ + x₁·2¹⁶ + x₂·2³² + x₃·2⁴⁸.

- **Exact arithmetic.** ADM, SBM, ROUM and DIUM on the run are exact arithmetic on N,
  modulo 2⁶⁴. So any sequence of them computes m·N exactly.
- **Each lane comes out right** whenever its own result fits in 16 bits.
- **Crossings cancel.** A carry or borrow that crosses a lane boundary part-way through
  is undone by the arithmetic that follows.
- **Reading lanes out.** Only when the lanes are read out separately does each negative
  lane hand its borrow back (add 1 to the lane above). `unpack` does this in ~107
  cycles. Packed results can go straight into the next SIMD operation.

### The multiply: acc = m·X

1. **Five forms of X.** X is kept in bank 0 as X, 2X, 4X, 8X and 16X. They are built
   once per multiplicand (~900 cycles including the load) and reused for every m it
   meets.
2. **The high-nibble routine** sets acc = H·X with the fewest ADM/SBMs of the five
   forms, shifts the run up a nibble (one DIUM), and jumps to the low-nibble routine.
3. **The low-nibble routine** adds L·X the same way and returns.
4. **Each routine is the shortest possible**, found by exhaustive search: at most 2
   terms for a signed high nibble, 3 for the others.

### Layout: a 16-byte stride, so no tables

Each group of 16 routines fills one page, 16 bytes apart. So the routine for a nibble
is found directly from m:

- the high routine starts at page + (m & $F0);
- the low routine starts at page + 16·(m & $0F), which is a nibble swap and an AND.

The dispatch, per multiply, is two moves, two ANDs, a 4-cycle nibble swap and a CAL to
a trampoline that makes the indirect jump.

### Signed m: no nibble shift

For a signed m, X is kept in seven forms instead of five: X, 2X, 4X … 64X. These fill all
56 general bank-0 registers, so the two jump bytes live in the low bytes of the unused
V1/V2 index registers.

- **The high routine builds 16H·X directly** from 16X, 32X and 64X, so it needs no
  DIUM. For example −8 = −64−64 and 7 = 64+32+16, at most 3 terms.
- **The saving.** Across all 16 values that is only 2 more terms than before, and it
  drops a 38-cycle DIUM from 15 of them.

### Unsigned m: as before

The unsigned high page keeps clear, terms (from X…16X), then DIUM, because 15·16 can't be
made cheaply from 16X, 32X and 64X. The two unsigned routines that need three terms
(11 and 13) finish in an 18-byte spill area.

### Building the forms

The forms are built through a RAM copy of X: one LDM per form, then shifts.

- **DIUM** multiplies by 16 and leaves carry clear.
- **ROUM** multiplies by 2. It adds through the carry, so it needs a 10-cycle carry
  clear first, unless a DIUM has just cleared it.

```bash
python3 examples/space/nibble.py
```

| m | Forms | 4-lane multiplies | Exact (packed and unpacked) | Cycles | Per lane | Building the forms (incl. test loads) |
|---|---|---|---|---|---|---|
| signed −128…127, lanes ±255 | 7 | 99 | yes | **260** | **65** | ~1240 per X |
| unsigned 0…255, lanes ±128 | 5 | 99 | yes | 292 | 73 | ~930 per X |

The two extra forms cost about 310 cycles per multiplicand and save about 29 per signed
multiply. A caller that applies only a few multipliers to each X can build just the five
forms (`emit_forms(a, 5)`) and use the unsigned page with sign handling.

How the cost of a 4-lane signed multiply came down:

| Version | Cycles |
|---|---|
| First version, with jump tables | 365 |
| Pages set once, nibbles built straight into I0 | 315 |
| 16-byte stride, no tables | 289 |
| High routine from 16X/32X/64X, no DIUM | **260** |

### Tried and set aside: chaining the routines through the return stack

The idea:

- Each routine is just its terms plus RTN.
- The caller pushes the chain of routine addresses below its own return address, so each
  RTN pops the next routine.
- One clear and one DIUM would serve a whole dot product.

Why it doesn't pay for a single multiply: any deeper CAL overwrites the chain slots, so
all six chain bytes have to be rewritten every time, about 85 cycles. Worth revisiting
for dot products.

## Dot products, chained through the return stack

`dot.py` computes acc = m₀·X₀ + m₁·X₁ + m₂·X₂ for four 16-bit lanes, with the mⱼ signed
bytes. The nibble routines are chained through the return stack: each routine ends in
RTN, which pops the next routine.

- **Expanded vectors.** Each Xⱼ is kept as its seven forms X, 2X … 64X, 56 bytes. For a
  ship's vertices these are model constants and sit in ROM.
- **The chain.** Bank 0 holds one vector's forms at a time, so the chain is:

  LOAD, H(m₀), L(m₀), LOAD, H(m₁), L(m₁), LOAD, H(m₂), L(m₂), EXIT

  - LOAD pulls the next seven runs through a post-incrementing pointer.
  - H adds 16H·X straight from 16X/32X/64X.
  - L adds L·X from X…16X.
  - Every routine is the fewest terms, then RTN.
- **No clear or shift inside the chain.** The accumulator is cleared once per dot
  product, and nothing in the chain shifts it.
- **The chain buffer.** It is 20 bytes of RAM. Its constant bytes (pages, LOAD, EXIT)
  are written once. Per dot product only the six routine low bytes are written, straight
  from the nibbles (16-byte stride).
- **Entry and exit.** The entry saves SP, points SP at the buffer and RTNs into it. EXIT
  restores SP, and its RTN returns to the caller.

```bash
python3 examples/space/dot.py
```

| | |
|---|---|
| Dot products (3 terms × 4 lanes) | 30, all exact |
| Cycles per dot product | **1833** (611 per 4-lane multiply-add, 153 per lane) |
| ROM | two 16-routine pages (244 and 247 bytes), plus 42 bytes of entry/LOAD/EXIT |
| RAM | the 20-byte chain buffer |

Where the cycles go, per dot product:

| Part | Cycles |
|---|---|
| Loading the forms (3 × 7 runs of 8 bytes) | ~1000 |
| The nibble routines' adds, subtracts and RTNs | ~465 |
| Writing the chain's six low bytes, and the CAL | ~250 |
| Entry (clear, save SP) and exit | ~110 |

The arithmetic is now cheap: about 155 cycles per term for both nibbles. Loading the
forms is over half the time, because bank 0 holds one vector's forms at a time.

## A matrix times four vectors

`mat.py` computes a 3×3 matrix (signed bytes) times four vectors at once. The chain runs
column by column, so each Xⱼ's forms are loaded once and used for all three rows:

```
LOAD, H0, L0, H1, L1, H2, L2   (column 0)   … columns 1 and 2 …   EXIT
```

- **Accumulators.** Each row has its own accumulator in bank 1 ($48, $50, $60).
- **Routine pages.** Each row has its own high and low page, so there are six pages.
- **The chain.** It is 44 bytes of RAM. Only its 18 routine low bytes are written per product.

```bash
python3 examples/space/mat.py
```

| | |
|---|---|
| Products (3×3 matrix × 4 vectors) | 24, all 72 rows exact |
| Cycles per product | **3327** (1109 per row, 370 per 4-lane multiply-add, 92 per lane) |
| ROM | six pages of about 245 bytes, plus 48 bytes |
| Compared with three separate dot products | 5499 cycles; this is 40% fewer |

That is 36 signed 8×16-bit multiply-adds in 3327 cycles.

## Milestone 2: one tumbling ship

![The ship tumbling on the emulated fx-7000G](ship.gif)

`ship.py` draws an original 9-vertex ship as a hidden-line wireframe, entirely on the
NM-320. Each frame:

1. **Turn.** The three axis vectors (16-bit, 1.0 = $7000) turn by two Minsky rotations of
   1/16 rad. The matrix bytes are their high bytes. A Python run of 5000 frames stays
   within 4% of orthonormal, so this milestone needs no tidying.
2. **Chain.** The matrix's routine bytes are written into the `mat.py` chain once per
   frame, plus a 6-byte chain for the depth row alone.
3. **Vertices**, four per CAL through the matrix. They are then projected through one
   4 KB table, P[z][x] = x·F/(D+z), indexed by the lanes' high bytes.
4. **Faces**, four normals per CAL through the depth-row chain. A face is visible when its
   view depth is below a per-face threshold, so the test is correct under perspective.
5. **Edges** are drawn if either face is visible, by `lines.py` (next section).
6. **LCD.** The buffer streams out 8 bytes at a time and is cleared behind. The line cells
   already write the LCD's bit order, so nothing is reordered.

The Python model takes the same integer steps. Its frames match the emulator's LCD
pixel for pixel.

```bash
python3 examples/space/ship.py
```

Add `gif` to also record the GIF.

| Frame | Cycles | fps (at 910 k cycles/s) | First version |
|---|---|---|---|
| 0 | 50,486 | 18.0 | 60,488 |
| 7 | 61,340 | 14.8 | 74,574 |
| 40 | 53,592 | 17.0 | 64,586 |
| 111 | 53,706 | 16.9 | 64,700 |
| 250 | 49,604 | 18.3 | 59,572 |
| 399 | 58,764 | 15.5 | 71,038 |

Where frame 40's cycles go:

| Part | Cycles | First version |
|---|---|---|
| Sending to the LCD, with the clear | 17,832 | 22,248 |
| Line drawing | 13,712 | 20,310 |
| Matrix chains (3 vertex batches, 4 normal batches) | ~13,800 | ~13,800 |
| Unpacking and projecting the vertices | 3,040 | 3,040 |
| Turning the axes and writing the chains | 2,224 | 2,224 |
| Edge selection | 1,570 | 1,570 |
| Face tests | 1,426 | 1,426 |

### Line drawing: walks through precompiled cells

The first line routine was an ordinary Bresenham loop. It did a read, OR and write of RAM
for every pixel, plus a loop count and a branch: 96 cycles a pixel. `lines.py` replaces
it.

- **The block.** A line works on an 8-byte block of the frame buffer held in registers
  $00–$07. Memory is read with one LDM and written with one STM per block.
- **The cells.** There is one precompiled cell per (register j, row k of the band). Where
  the code is running *is* the pixel position. A cell is three instructions:
  `OR R_j,bit_k`, the Bresenham subtract, and a conditional jump. It falls through to
  the next cell along the major axis, so **every pixel costs 30 cycles**.
- **No cost for a minor step.** The step's `ERR += major` is deferred into a second grid
  of cells. Those cells add (major − minor) instead, and there a carry means "no step".
  So a step costs no extra instructions.
  - The first grid is laid out along the major axis.
  - The second is laid out along the diagonal.
  - Each grid's usual successor is its fall-through.
- **No end test per pixel.**
  - Mostly-horizontal lines enter their first block part-way in (Duff's device), so the
    line ends exactly at a block end. The block count is the only test.
  - Mostly-vertical lines are counted in bands. The last band is walked to its bottom,
    then the rows past the end are masked off.
- **Setup is one path per quadrant.** Each path is fixed for a quadrant and major axis,
  so it has no direction tests.
  - The entry cell comes from two table reads. Row k of each x-major grid starts its own
    page, with cell j at byte 9j.
  - The rest of those pages holds the diagonal chains and the stubs.
- **The LCD's bit order is free.** Each cell's OR immediate is its row's bit in the LCD's
  own order (3,2,1,0,7,6,5,4). The buffer goes to the LCD as it is, which saves the
  3,000 cycles of nibble swaps per frame.

Frame 40, lines: 13,712 cycles for 11 lines and 154 pixels (it was 20,310):

| Part | Cycles |
|---|---|
| Cells (30 a pixel, incl. a few rows walked past the ends) | 4,990 |
| Setup (~450 a line) | 4,938 |
| Block and band changes | 3,076 |
| Masking the last band of mostly-vertical lines | 708 |

Across 18 sampled frames, line drawing averages 17,776 cycles, down from 26,208 (−32%).
The pixels themselves now cost a third of what they did. This ship's lines are short,
about 15 pixels, so per-line costs are now the larger share.

The code is 7.2 KB, in the free CPU $1800–$3BFF window, plus 0.8 KB of tables.

## Milestone 3: flight

![Flying past the ship on the emulated fx-7000G, with the arrow keys](flight.gif)

`flight.py` adds flight to the ship of milestone 2. The ship flies in from ahead, turning
about its own axes, and passes the player. The arrow keys roll (left, right) and pitch
(up, down), and 12 stars stream past. When the ship leaves, it comes back from one of four
starting places.

The world moves, not the player. Every object is a 16-bit vector in view space: the
ship's three axis vectors, its position P, and the stars. Each frame:

1. **Motion.**
   - The ship turns by Minsky pairs between its own axis vectors, then moves along its
     nose.
   - The player's speed moves P and the stars towards the camera.
   - A held key turns every vector by a Minsky pair in view space: (X, Y) to roll,
     (Y, Z) to pitch.
2. **Tidying**, one step a frame, chosen by a frame counter. A step either removes one
   axis's part along another, keeping the nose as the reference, or pulls one axis's
   length back towards 1. It uses three quarter-square multiplies of high bytes.
   - Over 3,000 frames of flying and turning, the axes stay within 4.2% of orthonormal.
     Without tidying they reach 8.6%.
   - Most of what remains comes from the Minsky step itself, which at 1/16 rad is
     slightly elliptical.
3. **Vertices.** `mat.py`'s chain gives M·v, four vertices at a time, and
   V = (M·v) >> 3 + P.
   - Each vertex gets an outcode: the x and y edges of the view and a near plane.
   - Inside vertices are projected. A 7-step division gives t = |X|·128/Z, then a table
     gives the pixel.
   - The view is 90° across: |X| < Z and 1.5|Y| < Z.
4. **Faces**, culled in model space.
   - The eye's direction from the ship is e = Mᵀq. Here q is P, shifted right by s so that
     it fits in 6 bits. This takes nine quarter-square multiplies.
   - e becomes the row of milestone 2's depth-row chain. One CAL per four normals gives
     n·e, and each face has a threshold for each s.
   - 99.0% of face tests agree with exact geometry. The rest are faces seen almost
     edge-on.
5. **Edges.** There is no clipping in 3D (see "Lines that clip themselves" below).
   - A vertex inside the view takes the 7-step division, as before. Any other vertex in
     front of the near plane is projected too, off screen: its division gets two more
     quotient bits, and a vertex more than 120 pixels from the centre is marked far.
   - An inside vertex's pixel is always on screen (the tables clamp it), so its outcode
     of 0 tells the line setup that end needs no test.
   - An edge with both ends beyond one plane is skipped, and so, for now, is an edge with
     a far end.
   - The others go to `lines2.py` in offset coordinates (x + 80, y + 96, all in a byte),
     which draws only the part on screen.
   - A ship with a vertex behind the near plane is not drawn. It is passing beside the
     player by then.
6. **Stars.** A star that has left the view comes back, far away, from a table of 32
   places. The others are projected like vertices and plotted.

The Python model takes the same integer steps. For each of 67 frames, it is set to the
state before the frame, with the keys of a fixed schedule. Every frame matches the
emulator's LCD pixel for pixel.

```bash
python3 examples/space/flight.py
```

- Add `gif` to also record the GIF, with arrow keys pressed through the emulator's
  keyboard.
- Use `model` to run the model alone: drift with and without tidying, culling against
  exact geometry, and a longer GIF in `out/`.

| Frames (67 checked) | Cycles (loops) | fps (at 910 k cycles/s) | Fully unrolled | With bisection clipping |
|---|---|---|---|---|
| No ship on screen (stars only) | 64,650 | 14.1 | 63,182 | 58,690 |
| Median | 106,676 | 8.5 | 102,728 | 93,344 |
| Worst | 117,422 | 7.7 | 113,342 | 133,264 |

The vertex, face, edge and transform stages are loops (3.6 KB of code; it was 5.5 KB unrolled).
The loops cost about 4% at the median.

Where the cycles went with bisection clipping (before `lines2.py`):

| Part | Frame 40: ship in view | Frame 405: ship at the edge, two keys held |
|---|---|---|
| Sending to the LCD, with the clear | 17,870 | 17,870 |
| Projection: outcodes, divisions, tables (9 vertices, 12 stars) | 24,880 | 28,392 |
| Matrix chains (3 vertex batches, 4 normal batches) | 13,484 | 13,978 |
| Lines and edge selection | 17,214 | 10,772 |
| Clipping | — | 22,780 |
| Vertex and face set-up, incl. e = Mᵀq | 11,894 | 11,364 |
| Multiplies and tidying | 6,136 | 6,228 |
| Motion and keys | 3,562 | 11,066 |
| Star loop | 3,528 | 3,762 |
| **Total** | **98,588** | **126,232** |

The code is 5.3 KB in the high window plus 1.6 KB of shared routines (outcode, division,
projection, multiply, clipping, tidying, edges), with about 3 KB of tables.

### Lines that clip themselves (`clipline.py`, `lines2.py`)

The bisection clip was replaced by a line drawer that starts on screen and counts to the
edge. `clipline.py` is its model and `lines2.py` the NM-320 code.

- **The walk.** Every line is one Bresenham walk from its first visible pixel, in one of
  eight directions. Run backwards, Bresenham is Bresenham: with e' = amaj − 1 − err, the
  walk from the far end sets the same pixels, and at the far end e' is the constant
  amaj − 1 − amaj/2. So:
  - **Case A**: the start (the major axis's low end) is on screen. Walk forward from it.
  - **Case B**: only the end is on screen. Walk backward from it.
  - **Case C**: neither end is on screen. The first visible pixel comes from one multiply
    and two 16 ÷ 8 divisions.
- **The count** runs only to the major axis's edge, which is one subtraction. Leaving
  through a minor edge is caught by the stubs that run anyway: a shallow line at the band
  change, a steep line when its block is re-centred for the next band. The 8 guard columns
  each side take the few pixels a steep line draws before that.
- **The cells.**
  - **Shallow lines** keep the row as a one-bit mask register, so a cell is per column
    only: `OR R_j, M`.
  - **Steep lines** pick the column register through the AS port (`OR @AS, B_k`, with the
    row bits in bank 0), so a cell is per row only.
  - Eight sets of 8 + 8 cells replace the old (column, row) grids.
- **Frame buffer bit order.** Rows are now top first (`$80 >> row`), so a row step is one
  shift and the band edge is its carry. The LCD copy swaps nibbles back with one `SWPM`
  per 8 bytes, about 3.5 k cycles a frame.

| | Old `lines.py` | `lines2.py` |
|---|---|---|
| Code | 7.2 KB | 3.9 KB (cells 2.0 KB, setup 1.9 KB) |
| Tables | 0.6 KB | 0.8 KB (with the 320-byte projection table) |
| Off-screen ends | clipped in 3D by bisection | drawn from the on-screen part |
| A one-pixel line | 554 cycles | 1,004 cycles |
| Horizontal, 96 pixels | 50.6 cycles a pixel | 55.3 |
| 45°-ish, shallow / steep | 60.1 / 59.4 | 75.4 / 90.1 |

Tested against the model: 24,000 lines through the cells, and 3,600 random line ends
through the setup (many far off screen), with every pixel matching. Flight's 67 frames
match the model pixel for pixel.

Frames with clipping got faster, and the worst frame dropped from 133 k to 117 k cycles.
The median rose from 93 k to 105 k cycles, for three reasons:
- the setup costs about 450 cycles more per line;
- off-screen vertices take the longer division (inside ones no longer do);
- the nibble swap costs about 3.5 k cycles a frame.

The setup runs about 90 instructions for a one-pixel line, against about 50 for the old
one, and much of that is moving values between the two register banks.

### What flight costs, and what to try next

Flight adds about 45 k cycles per frame to milestone 2's 53 k. Most of it is per-point
division: 21 points, two divisions each, at about 300 cycles a division. Three things to
try next:

- **Stars in screen space.** Stars cost about 17 k cycles a frame. Moving them as screen
  points, with a depth class that sets their speed, would drop their divisions.
- **A reciprocal per point.** Divide once for 1/Z, then multiply X and Y by it, instead of
  dividing twice.

## Unrolled into ROM: the model's coordinates baked into code

(A specialised alternative, kept for comparison.)

A ship's vertex coordinates never change; only its rotation matrix does. `unroll.py`
turns the SIMD around:

- **Lanes hold a matrix column.** The four lanes of a run hold column j of the matrix
  (m₀ⱼ, m₁ⱼ, m₂ⱼ) and a spare.
- **Each vertex is a ROM routine.** It is straight-line code computing
  x·col₀ + y·col₁ + z·col₂, with the bits of x, y and z fixed in the code: one ROUM per
  bit, one ADM per set bit. That gives all three output coordinates at once, with no
  bit tests and nothing generated per frame.
- **Signs are fixed in the code too.** Columns are kept in RAM in two forms, m+64 and
  64−m (both 0…128). The routine for a negative coordinate adds the second form. Either
  way the leftover is K = 64(|x|+|y|+|z|), a constant of the vertex.
- **The constant costs nothing.** The lanes start at (B−K)/2ˢ, loaded from ROM, where
  S is the vertex's shift count. So every result comes out as its true value plus one
  fixed bias B. B is chosen per model: a multiple of 64 and at least the model's largest
  K. A single LDM therefore replaces the clear and all the constant subtractions.
- **Per ship per frame**, the columns are loaded with six LDMs (~230 cycles). The engine
  keeps each ship's matrix in RAM in that form.

```bash
python3 examples/space/unroll.py
```

| Coordinates | Vertices | Exact | Per vertex | Per multiply |
|---|---|---|---|---|
| Random, −127…127 | 43 | yes | 704 | 78 |
| Designed: 0, 8, 16, 24 … 96 | 40 | yes | 456 | 51 |
| The same model stored at 1/8 scale: 0, 1, 2 … 12 | 42 | yes | **335** | **37** |

The model's 1/8 scale goes back in for free at the perspective step.

### All the approaches so far, for a 12-vertex ship

| Approach | Cycles per frame |
|---|---|
| Scalar quarter-square multiply | ~25 k |
| SIMD, bit tests at run time | ~11.7 k |
| SIMD, pass generated into RAM each frame | ~9.3 k |
| **Unrolled in ROM, designed model at 1/8 scale** | **~4.3 k** (including loading the columns) |

ROM cost: about 3 bytes × (ROUMs + ADMs) + 5 bytes of code, plus 8 bytes of starting
lanes, per vertex. That is about 40 bytes per vertex.

The same trick fits everything that multiplies by a model constant:

- **Face normals for back-face culling.** A constant normal · a variable view vector.
- **Ship-to-ship geometry** taken from model data.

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

## The Lantern in flight (`python3 flight.py station`)

`flight.py station` flies the station (`station.py`) instead of the ship. It has 28 vertices (the hull's
24 plus the 4 corners of the docking slot), 20 faces and 46 edges. The station spins about its own axis;
there is no own motion. Both objects use the same code.

- The render stages are loops, so the object's size changes only tables and buffers:
  - Transform and faces: `matgo`/`zgo` read a 168-byte batch through I1 and leave it on the next
    batch, so the loops just run on. I0 walks P and the thresholds; I2 walks the outputs.
  - Vertices: the counters 6v and VCODE + v are in bank-1 $59/$5A, last vertex first.
  - Edges: a table at $B200 (va, vb, f1, f2; 4 bytes each), indexed by bank-0 $20, last edge first.
    The face flags are read from VIS through the edge's f1 and f2.
- The per-vertex buffers are at $4A00-$4B82, with room for 28 vertices and 20 faces. The face
  thresholds are 64 bytes per scale at $BC00.
- 67 frames checked against the model: 0 pixels differ. Cycles: min 90,382, median 179,156,
  max 196,238 (5.1 fps median at 910 kHz). Code: 3.2 KB. `flight-station.gif` is the recording.
### Throttle and docking checks

- **Throttle:** GRAPH speeds up and RANGE slows down, by 2 a frame, between 0 and 48. These keys sit
  on the same keyboard row as the arrows, so the one existing key read covers them. The ship has the
  throttle too.
- **Docking check (`dock_state`):** the camera's place in the station's frame is
  c = -M^T P / 6272 model units. The culling already makes e = M^T q with q = P >> s, so c = -e 2^s / 6272,
  and the slot's limits become per-s tables of thresholds on -e (`DKT`). The NM-320 does the same sums.
  - BEHIND: c_z <= 0.
  - Far (c_z beyond the front face): APPROACH if |c_x|, |c_y| < c_z / 8 and the slot is level
    (|ay| < |ax| / 4, from column 0's high bytes); LINED UP if in that cone but not level;
    OFF AXIS otherwise.
  - Close: DOCKED if inside the slot's 28 x 8 rectangle, level and at speed 16 or less; CRASH otherwise.
- **Status line:** drawn with `station.py`'s 3x5 font. Each message is 32 column bytes in ROM (`MSG`),
  ORed into band 7 with 4 x LDM/ORM/STM.
- **Checks:** the station's 67 flight frames and 48 frames placed around the slot (which reach every
  state) are all pixel-exact. The station computes e even when nothing is drawn, so the status still
  updates; the ship skips that as before.

### Fly-through and DOCKED

- **Trigger:** a frame whose check says DOCKED sets the sequence counter `SEQ` ($4B84) to 1; CRASH
  sets it to 64. While `SEQ` is non-zero, the frame skips flight and draws the sequence instead.
- **Docking (frames 1-39):** frames 1-14 show the slot's rectangle rushing outwards, three nested
  copies at once, clipped to the screen. Each frame's segments are in a ROM table (`RIX`, `SEGT` at
  $A580), and each segment goes through the same line code as the edges. Frames 15-39 show
  "DOCKED", centred.
- **Crash (frames 64-83):** "CRASH", centred.
- **End:** the next spawn, with the throttle back at its starting speed.
- **Pacing:** a sequence frame costs only a few thousand cycles, so each one waits in a 16 x 256 loop
  to take about as long as a flight frame.
- **Beside the station:** a camera that passes beside the hull (|c_x| or |c_y| over 64 model units)
  now reads OFF AXIS, not CRASH.
- **Checks:** 11 extra test frames cover the sequence, including both ends where it respawns. Every
  dock case also checks that the calculator's `SEQ` in RAM equals the model's.
- **Recording:** `python3 flight.py station gif` also records `flight-dock.gif`. It starts on the
  axis at speed 12, with the spin timed to come round level as the camera reaches the slot.
- **Teaser:** `python3 demo_gif.py` records `flight-demo.gif` on the emulator, in real time. It
  cruises past the station's face, rolls left for 25 frames and pitches up for 19, and stops on
  the frame where LINED UP comes up with the station centred, about 42 s in. The key holds were
  tuned until the ROM saw exactly those frame counts.

![Teaser](flight-demo.gif)

### Speed gauge, RESPAWN and the success screen

- **Speed gauge:** a bar at the right of the status line, 1 pixel per 2 units of speed. Two tick
  marks show the docking limit (16). The frame is a 32-byte blit, and the bar ORs $38 into
  speed / 2 columns.
- **RESPAWN:** after any respawn (flying out of range, or the end of a sequence), the status line
  shows RESPAWN for 20 frames. The countdown is `RESPT` ($4B85).
- **Success screen:** after the rushing slot, "DOCKED" and "TOTAL nn". The docking count is kept in
  BCD (`DOCKN`, $4B86), so each digit is one nibble, drawn from a 4-byte glyph.
- **Font:** `station.py`'s font gains T, W and the digits 0-9. The message tables moved to $2E00
  and $2F00.
- **Checks:** pixel-exact. The placed tests also compare `SEQ`, `RESPT` and `DOCKN` in RAM with the
  model, including a count carrying from 9 to 10.

### Clipping long lines in 3D

Only edges with an end far off screen (t >= 320) or behind the near plane take this path. The edge
routine already tests the two end codes, and it now sends these edges to `eclip` ($3400) instead of
skipping them. Normal frames don't run any of it: they are 20 cycles quicker, because the whole-object
near-plane skip is gone.

- **Bisection in 3D, no division:** start from a point that projects (an end, or an inside point) and
  walk towards one that doesn't. Each step takes the midpoint, g >> 1 + b >> 1 + (g & b & 1), which
  can't overflow. It is kept when it is inside the guard frustum (Z >= 256, |X| >> 1 < Z,
  |Y| >> 1 < Z), where t < 256, so `projx` always succeeds. After 14 halvings, the point is projected
  and drawn by the usual line code.
- **Both ends out:** the clip tries the edge's 1/2, 1/4 and 3/4 points for an inside point. If one is
  inside, it bisects from there towards each end. If none is, the edge is dropped.
- **Behind the near plane:** an object with vertices behind the near plane is now drawn, clipped,
  instead of skipped whole.
- **Docking:** the dock check now fires as the front face reaches the near plane (58 + 5 model units,
  `ZT`), the moment it can no longer be drawn, so the slot's edges stay on screen until the sequence
  takes over.
- **Cost:** about 5-10k cycles per clipped edge. Ship frames that used to blank (ship behind the
  camera's near plane) or drop lines now cost 120-150k.
- **Checks:** all flight frames, placed dock cases, 13 frames of the docking run and 3 searched cases
  (inside only at 1/4, only at 3/4, and nowhere) are pixel-exact. `CLIPS` counts each case.

### Station and ship together (`python3 flight.py both`)

`flight.py both` flies the ship around the station. Docking, the gauge and the status line work as
in `flight.py station`.

- **One render routine:** the per-object values (where its columns, P, batches, thresholds and edges
  are; its vertex, face and edge counts; its shift) now come from a 19-byte descriptor instead of
  being built into the code. Each frame copies an object's descriptor from ROM to `CUR` ($4BC0) and
  calls `obj`. All three modes use this, so the ship and station builds use the same code.
- **The shift:** V = (M v) >> 1 for the station and >> 3 for the ship. Every vertex is shifted by 1,
  and by 2 more when the descriptor's flag is set: two arithmetic shifts compose exactly.
- **Order:** the ship is drawn first and the station last, so the station's e (for the dock check)
  is the one left in `DOCKE`.
- **Motion:** each object turns, moves, tidies and respawns from its own spawn table (in this mode the ship starts well off to one side of the station) (spawn
  counters at $4B81 and $4B87). The keys and the speed apply to both objects' vectors and to the
  stars. Only the station's respawn resets the speed and shows RESPAWN.
- **ROM:** in this mode the ship's tables sit in low ROM: batches at $2800, edges at $2CA0,
  thresholds at $3100, then OFFT and spawns. The descriptors are at $3880. The code is 5,500 bytes
  of the 6,096 available.
- **Cost:** the descriptor reads cost the single-object builds about 3k cycles a frame. With both
  objects, frames take 105k-285k cycles (3.2-8.7 fps at 910 kHz), median 206k.
- **Checks:** all three modes are pixel-exact: 67 flight frames each, and for the two docking modes
  78 dock cases. `flight-both.gif` is recorded with `python3 flight.py both gif`.

### Rolled back up: room for bigger optimisations

Several stages had been written out in full once per item. They are loops or shared routines again:

| Part | Before | Now |
|---|---|---|
| Frame-buffer clear at start-up, LCD copy | one loop per band (8 each) | one band loop |
| Starting vectors | a store instruction per byte | copied from a ROM table (`INITA`, $2770) |
| Own turns (Minsky pairs) | 3 rows x 2 steps per turn per object | one `turn` routine, n in a register |
| Player's turns (keys) | 4 copies of the vector loop | two routines (`kt+`, `kt-`), each on a pair of coordinates |
| Speed | one copy per P and per star | two loops (stride 24 for P, 6 for stars) |
| V = (M v) >> VSH + P | 24 shifts and 12 adds per batch, inline | one loop over the stored vertices |
| Status-line and message blits | 4 chunks at each of 6 call sites | one `blit` routine |

The code (CODE, $8800) shrank from 4,045 to 2,777 bytes for the ship, 4,752 to 3,455 for the station and
5,500 to 3,744 for both, which leaves 2,350 bytes free in the largest build. The loops cost about 3-4% (a
median frame of 115k cycles for the ship and 228k for both, from 111k and 221k). All three modes are still
pixel-exact.

### 8-bit stars

The stars made a fixed 24 divisions a frame (65% of all divisions in the ship-only mode). They are
points at a great distance, so they are now faked in screen space with no division:

- **State:** each star is 4 bytes: sx, sy (signed, half-pixels from the centre, Y up), its depth
  class as a flag bit, and a spare byte. The pixel is (48 + sx >> 1, 31 - sy >> 1).
- **Roll:** the same Minsky pair (>> 4) as the 3D vectors, on the bytes. Rolling the camera rolls
  the screen, so this matches the 3D version.
- **Pitch:** sy moves by 6 half-pixels, since one Minsky step (1/16 rad) is 3 pixels at F = 48.
- **Flying forward:** each of 4 depth classes has an 8-bit accumulator that adds (4 speed) >> class
  a frame. When it overflows, that class's stars stream outwards: s += sign(s) (|s| >> 3). Near
  classes overflow often and far ones rarely, which gives the parallax.
- **Respawn:** a star that leaves the screen comes back near the centre from a 32-entry table.
- **Cost:** about 11-12k cycles a frame less in every mode (median 104k for the ship, 167k for the
  station, 216k for both). The code grows by about 320 bytes. All three modes are still pixel-exact.
- **Trimmed after profiling:** the star loop tests the four turn keys only when one is held, and a
  star that neither streamed nor turned skips the off-screen test (star motion 5.4k -> 3.9k cycles for
  the ship). The rolled-up own-turn routine does the first 4 bits of its shift with one nibble shift
  (turns 5.5k -> 3.1k for the ship, 8.0k -> 4.5k for both). Means now 88k (ship) and 202k (both).

### Face normals baked into code

The face test was the matrix chain's `zgo` pass: three full column loads (7 forms each) for only the z
row's two nibble routines per column, about 320 cycles a face. The normals are model constants, so
each object now has a straight-line face routine instead:

- **Forms:** once per object, +eh_j and -eh_j (e's high bytes, sign-extended to 16 bits) go into bank
  0 at $00, $08, $10 and $18, $20, $28, 8 apart so that every 2-byte add lines up with the one
  accumulator ($60).
- **Per face:** n . eh by Horner over the normal's non-adjacent-form digits (shift the accumulator,
  then add the + or - form for each nonzero digit), then a shared tail (`ftl`) subtracts the
  threshold and stores the sign in `VIS`. The sum is the same exact 16-bit dot product as before, so
  the model is unchanged and all three modes stay pixel-exact.
- **Cost:** about 110 cycles a face. In `both` mode the matrix chain drops from 31k to 24k cycles a
  frame and the faces cost 3.7k; the mean frame goes from 202k to 197k. Medians: ship 95k (was
  100k), station 158k (was 164k), both 207k (was 211k).
- **ROM:** about 50 bytes a face. The emulator fetches instructions below $1800 from the CPU's
  internal ROM, so code can't go in the free low area; the ship's face routines sit at $38C0 and
  the station's in the main code. The normals' batches are no longer in ROM.

## Solid rendering, clipped up close (model)

`solid.py` is a Python model of solid rendering for the docking demo. Like
`examples/solids`, it draws into an edge-flag buffer filled by a running xor
along each row. Unlike them, it is clipped for close-ups:

```bash
python3 examples/space/solid.py
```

**What each edge draws:**
- A visible black face's edge is a **boundary**: one toggle per row.
- An edge whose two sides would look the same is a **line**: two toggles per
  row, one pixel thick. That covers a white face against the background, two
  white faces, and two black faces (the line shows white).
- The slot is a **decal**: a boundary polygon on the front face, which inverts
  it.

**Clipping:**
- **Near plane.** Faces are clipped in 3D before projecting. The cut adds a
  boundary edge, so a black face stays closed.
- **Top and bottom.** Off-screen rows are skipped. The first visible row's x
  comes from one division, and the pixels are the same as for the unclipped
  edge.
- **Right.** Toggles past column 95 are dropped, because the row's xor has
  already finished.
- **Left.** Each row starts outside at column 0, so every boundary crossing to
  the left of the screen still flips it. Off-left boundary rows toggle column 0
  instead, as one bit mask per band. A line's two toggles would cancel there,
  so they're dropped.

**The slot's inside.** The slot is an inside-out box, with its normals
pointing inwards. It's drawn in place of the decal while the camera is within
its cross-section, where all of it shows through the mouth.

**The ship.** The model's ship has its ridge and keel split in two, so its top
and bottom are each three strips across. The top is black down the middle with
white either side, and the bottom is the reverse, so both colours show from
most angles. The flight demo's ship is unchanged. It's checked flying in from far off, rolling and
yawing, and passing close on the left with its wing through the near plane.
It also tumbles at middle distance and crosses in front of the station, where
the two xor.

**Checking it.** The model is checked against a per-pixel parity fill of the
clipped, projected black faces. It covers a fly-in to the slot and into it,
the hull off the left, off the top and through the near plane, and the ship
close up. The worst run of wrong pixels in any row is 2, which is edge
rounding; a fill leak would run to the edge of the screen.

The model walks every row of an edge. Native code would jump over the
off-left and off-right stretches with one division each, at the row where
x crosses 0 or 95.

## The solid station in flight (`python3 flight.py station`)

Station mode now draws the Lantern solid, with `solid.py`'s scheme: edge toggles into the frame
buffer, filled by a running xor along each row as it goes to the LCD.

- **Model.** `draw_solid` in `flight.py` works from flight's integer vertices and its model-space
  culling. Every vertex in front of the near plane gets a 16-bit screen point, so no edge is ever
  too far off screen to draw. An edge with one end behind the camera is cut at the near plane by the
  same bisection as the wireframe clip, always from the end in front, so both of its faces get the
  same point. That point also closes each black face it borders. `solid_check.py` compares the model
  with a per-pixel parity fill of the clipped faces; the worst run of wrong pixels is 2.
- **Projection.** A vertex inside the frustum still uses the 7-step division and the tables, now
  unclamped. Any other vertex in front (`p16`) takes the whole part of |X| / Z by subtraction, then 7
  bits by the same division, and pix = (3t + 4) >> 3 in 16 bits.
- **Edges (`sedges`).** Each edge looks up what it draws from its faces' visibility. The byte
  `EACT` holds two bits for each of the four cases: boundary or line. A face's colour is in `FBLK`.
- **The walker (`sw`).**
  - It clips the edge's rows to the screen, with one 32/16 division for an edge starting above the
    top.
  - If both ends have 0 <= x < 240 and fewer than 256 rows, it takes the fast byte Bresenham rows
    (`fw`), as in `examples/solids`. A toggle past column 95 lands in unused bytes of the band's page.
  - Otherwise it walks 16-bit x with a quotient and a remainder. Columns left of the screen go to
    column 0, and those right of it are dropped.
- **Stars and status.** A star is two toggles (x and x + 1), so it xors. The status messages and
  the gauge's frame are stored as column differences, and the gauge's bar is two toggles, so the
  fill rebuilds them over the station. The sequence frames still use the plain LCD copy.
- **Checks.** All 67 flight frames and 78 dock cases are pixel-exact. Cycles: min 105,396,
  median 197,982, max 303,326 (4.6 fps median; the wireframe was 179,156 median). The extra
  costs are about 45k for the rows, 37k for the fill, 33k for the edge pass and 19k for the walker's
  set-up.
- **ROM.** The routines take about 1.9 KB, in four free gaps: `p16` and the near cut at $36F0, the
  edge pass at $A520, the walker at $B8A0 and the fast rows at $3180. The tables are at $3100.
  Ship and both modes are unchanged, and still wireframe.

### The solid three-strip ship (all modes)

Every mode now draws solid. The flight ship is `solid.py`'s three-strip ship: 11 vertices,
15 faces and 24 edges. Its colours follow the same rule: black down the middle of the top, white
down the middle of the bottom. It goes through the same routines as the station, with its own
`EACT`/`FBLK` tables found through its descriptor.

- **Checks.**
  - The ship's 67 flight frames are pixel-exact.
  - 20 close-ups are pixel-exact: tumbled, near the camera and through the near plane.
  - Both mode's 67 frames and 78 dock cases are pixel-exact.
  - `solid_check.py` (any mode) compares the model with parity fills. The worst run of wrong
    pixels is 4: two neighbouring narrow strips, each one pixel off from rounding.
- **Cycles (median / max):**

  | Mode | Median | Max |
  |---|---|---|
  | Ship | 132,768 | 237,760 |
  | Station | 197,982 | 303,326 |
  | Both | 263,464 | 336,378 |

- **ROM in both mode.** The fast rows move to $9E00 (the main code must end before them) and the
  edge tables to $2A00, beside the ship's low-ROM data.
