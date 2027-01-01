# A 2× faster free-zone renderer: what was tried, and why the NM-320 stops short

The goal was a free-zone Doom renderer (`examples/stellar/freezonenative.py`) close to twice as fast, judged on the
slowest frames. The target line was 0.55 × the slowest native frame: 1,016,131 cycles, against 1,847,510 for
pose 238 (zone 7). 148 of the 507 test poses were over that line.

## Where it ended

Changes built into the native renderer, pixel-identical on the 33-pose check:

| Change | Pose 238 |
| --- | --- |
| `SPANS2`: the clip test before the depth load and the T/B store (span-loop misses skip the rest) | 1,847,510 → 1,838,510 |
| LOG dispatches on its high byte with no tests; each ending sets its own integer part | → 1,824,672 |

That's about 1.2% on the worst frame (mean of 33 poses: 802,379 → 795,366 for the LOG change).

Measured but not built:

| Idea | Estimated on pose 238 | Why it stopped |
| --- | --- | --- |
| Order facts as ranks (about 160–220 bytes a zone) | 2–3% (`freezonerankgain.py`) | The native code compares per face with a single 16-bit subtract; ranks only help by skipping unneeded values and setup |
| Four 8×8 products as lanes for `XTERM` / `YTERM` | ~1.5% (`freezonemulbench.py`) | The multiply path is only ~6% of the frame |
| Per-frame cos / sin product tables | ~1.4% (`freezonemultab.py`) | As above |
| Small-EXP pages (one lookup when the integer part is 7 or less) | ~2.5% | Needs 2 KB of aligned pages: ROM has ~6 KB free in fragments, RAM has no free page |
| Register layout and inlining in `DEPTH` and `VALS2` | a few % | Not built |
| 16-bit instead of 24-bit rotation products | ~0.5% | Not pixel-identical: 203 pixels over 10 of 33 poses, all one-pixel edge shifts (`TRUNC16=1`) |

Together, perhaps 8–12%, against the 45% needed.

The rungs that did reach the line were structural. In the zone 7 ladder (`freezoneladder.py`), stored
visibility, window trees and stretches cut into pieces in advance gave 2.47×. But the stores they need start
around 14 KB, with the ROM and RAM already nearly full.

## Why

The profiles kept showing the same thing:

- **Arithmetic is cheap.** The run instructions do 4–8 bytes of add, subtract, shift or logic in one 38-cycle
  instruction. Four 8×8 products as lanes spend only ~190 cycles on all their arithmetic.
- **Data-dependent steps are expensive.** Every lookup pays 30–50 cycles to set a pointer, every dispatch ~30,
  every copy between two bank-1 registers 20 (through bank 0). EXP spends ~20 of its ~152 cycles shifting; the rest
  is lookups, dispatch and moving the result. In the lanes version, the gather is 55% of the cost.
- **A renderer's worst frames are made of those steps**: many small lines, spans and values, each needing its own
  decision and lookup.
- **The usual way round that is memory**: tables, stored orders, stored visibility. And ROM and RAM are nearly
  spent.

So the worst frames are bound by memory as much as by cycles.

## Tricks that did pay on this chip

- **Let the jump table do the tests.** Dispatching straight on a byte through a table of endings in one code page,
  with each ending hard-coding what it knows, beat test-and-branch chains (the LOG change).
- **Skip work as early as possible.** Moving a clip test to the front of a loop saved the loads and stores behind
  it (the `SPANS2` change).
- **Lanes must never carry.** Lanes sharing one `addm` or `subm` have to be offset so no lane's carry or borrow
  reaches its neighbour. An unbiased negative seed gave wrong answers in the first table build.
- **Computing an offset rarely beats looking it up.** One `ld_ro` is 18 cycles; computing the same offset took
  four instructions.

## Tools

- `freezoneiprof.py`: cycles per source line for `DEPTH`, LOG and EXP on one pose (a label before each
  instruction, so the optimiser keeps them apart; ~0.4% slower).
- `freezonemulbench.py`, `freezonemultab.py`: the 8×8 multiply benchmarks, checked against Python.
- `freezonerankgain.py`: what order ranks can save, in the native renderer's own terms.
- The switches `LOGFOLD=0` (the old LOG) and `TRUNC16=1` (16-bit rotation products) in `freezonenative.py`.
