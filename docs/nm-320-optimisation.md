# NM-320 optimisation: the optimiser and the instruction-set tricks

As of 31 December 2026. A companion to [nm320-reference.md](nm320-reference.md), which covers the instruction set itself. This note is about making code fast: the cost model, the cheap instructions worth reaching for, the idioms that came out of the stellar renderer (`examples/stellar/freezonenative.py`), and `tools/nmopt.py`, the whole-program optimiser that runs over the assembler's output.

Every cycle count here was measured in the emulator (`tools/ibench.py`: 10 copies in a 200-pass loop), not taken from a datasheet. On the renderer, the optimiser and the register-layout work together took the 9 profile poses from 8.68M to 7.76M cycles (−11%), with pixels unchanged.

## The cost model

In external ROM an instruction costs **2 cycles per byte to fetch, plus its own execution**. That one rule explains most of the table below:

- The two-byte single-register instructions (`byu`, `biu`, `rou`, `inv`, `swp`, and so on) add nothing to the fetch, so they cost 4 cycles: the floor.
- A typical three-byte instruction costs 10: 6 to fetch, 4 to execute.
- A run instruction over n registers costs about 6 + 4n (14 for 2, 38 for 8).
- A memory access adds about 8 (a one-register `ldm` is 18).

So, when choosing between two ways of doing something, count bytes as well as instructions. A 2-byte instruction that replaces a 3-byte one saves 6 cycles, and one run instruction that replaces two single ones saves 6 too.

| Instruction | Bytes | Cycles | Note |
| --- | --- | --- | --- |
| `byu`, `byd`, `biu`, `diu`, `did`, `rou`, `rod`, `swp`, `inv`, `cmp` | 2 | 4 | the floor |
| `pstfl` | 2 | 8 | set every flag from a register |
| `adw` / `sbw` (pointer ± imm8) | 2 | 10 | |
| `st_imm` (store an immediate) | 2 | 10 | |
| `st_inc` | 2 | 16 | |
| `ld`, `ld0`, `movrr`, `movrr0`, `sb`, `ad`, `an`, `xorrr`, `bit_i`, `ldw` | 3 | 10 | |
| `jmp` (taken or not) | 3 | 10 | |
| `xc` (swap a bank-1 and a bank-0 register) | 3 | 10 | |
| `ijmp` (computed jump) | 3 | 12 | |
| `addm`, `subm`, `tsbm` (2 bytes) | 3 | 14 | |
| `adm_i`, `sbm_i`, `tsbm_i` (2 registers ± imm6) | 3 | 14 | a 16-bit add of a small constant |
| array move, 2 registers (`$155` / `$15D`) | 3 | 14 | a 16-bit move between banks |
| `ld_ro` (table lookup: pointer + bank-0 offset) | 3 | 18 | the pointer is unchanged |
| `ld_io`, `st_io` (pointer + imm8) | 3 | 18 | |
| `ldm`, `stm`, 1 register | 3 | 18 | |
| `ldm`, `stm`, 2 registers | 3 | 22 | |
| `cal` plus its `rtn` | 4 | 28 | |
| any 8-register run (`xrm`, `ldm_fill`, `cmpm`, `dium`, array move, ...) | 3 | 38 | |
| `ldm` / `ldm_io` / `stm_io`, 8 registers | 3 | 46 | |
| `stlem`, 8 registers | 3 | 70 | |
| `bup` (block copy) | 1 | about 16 a byte | 256 for 16 bytes |

## Instruction-set tricks

### Cheap two-byte instructions

- **Zero a register:** `byu r` (4 cycles) instead of `ld r, 0` (10). It also clears carry, so use it only when the flags are dead. The optimiser makes this swap itself when it can prove that.
- **Clear carry:** `byu` on any dead scratch register (4) instead of `clc()` = `an $5F, $FF` (10). The optimiser does this before a rotate.
- **Set carry:** `inv` on a dead scratch register (4). `stc(scratch)` takes the register; the default `$5F` is inverted, so pass another one if `$5F` is live.
- **Shift left one bit with no stale carry:** `biu` (4), rather than `clc` + `rou` (14).
- **Shift by 4:** `diu` / `did` on one register, `dium` / `didm` on a pair (14 for two bytes, against 4 × 8 = 32 for single-bit steps).
- **Swap nibbles:** `swp` is the one 4-cycle instruction that leaves every flag alone.
- **Pointer steps:** `adw i, n` / `sbw i, n` (2 bytes, 10 cycles) move I0, IY or IZ by up to 255, with carry into the high byte. Use them instead of reloading with `ldw` or adjusting the low byte. Typical use is stepping to a field, or setting a pointer one byte back before a pre-incrementing `stm`.
- **Store a constant:** `st_imm(i, k)` (2 bytes, 10 cycles) instead of `ld r, k` + `stm`.

### 16-bit and multi-byte work

- **16-bit moves between banks.** Opcode `$155` (Xary `OpLd`: bank-1 run ← bank-0 run) and `$15D` (Yary `OpLd`: bank-0 run ← bank-1 run) copy a register run of up to 8 bytes: 14 cycles for 2, against 20 for two `movrr`. `asm.py` has no method for them. Instead, write the moves as consecutive `movrr` (or `movrr0`) instructions between **aligned** registers, and the optimiser merges each run into one array move. On the renderer, choosing registers so that the 16-bit copies were aligned (or vanished) took the profile poses from 8.06M to 7.76M (commit `e713957`). Examples:
  - EXP's result `$00:$01` lands straight in `$48:$49`.
  - The log `$02:$03` pairs with `$4A:$4B` or `$52:$53`.
  - A pointer in `$2C:$2D` pairs with `$54:$55`.
- **Alignment is the rule for every two-run instruction** (`addm`, `subm`, `tsbm`, `andm`, `orm`, `xrm`, array moves): destination and source must have the same low 3 bits, and each run must stay inside one aligned group of 8 registers. So `subm($4A, $02, 2)` is fine, while `subm($48, $02, 2)` and `addm($56, $00, 2)` are refused by the assembler. Plan the layout before writing the code: put a value that meets bank-0 `$02:$03` in a bank-1 pair ending in 2:3.
- **Small 16-bit constants:** `adm_i(lo, hi, k)` / `sbm_i(lo, hi, k)` add or subtract k < 64 across a pair in one 14-cycle instruction. The 8-bit way (`sb lo`, a carry jump, `sb hi`) costs 30. The optimiser converts that pattern for you when it sees it.
- **Compare without a scratch copy:** `tsbm(d, s, 2)` / `tsbm_i(lo, hi, k)` set the flags of a 16-bit subtraction and store nothing; carry means `d < s` (unsigned). For signed values, subtract and test the sign of the high byte.
- **Negate a 16-bit or longer value:** `cmpm(first, last)` negates a run in place.
- **Fill registers with a constant:** `ldm_fill(first, last, k)` sets up to 8 registers to k < 64 (38 for 8). The optimiser merges `ld r, k; ld r+1, k` into a fill.
- **Exchange:** `xc(d, s)` swaps a bank-1 and a bank-0 register (10 cycles); `xcm` does it for a run. `xcls` and `xchs` rotate the four nibbles of a pair left or right, a 4-bit shift across two bytes with wraparound (`OpXcls` / `OpXchs` in `src/exec.pas`).
- **There is no same-bank move.** Copy bank 1 to bank 1 through bank-0 `$1D` (`b1(a, dst, src)` in freezonenative: `movrr0($1D, src); movrr(dst, $1D)`). Keep to that convention: the optimiser recognises the `$1D` bounce and often removes it (see `copyprop`, `coalesce` and `bounce-test` below). For a bank-0 operand staged for an ALU op, use `$1C`.

### Flags: the traps

- **`bit_i(r, mask)` sets the flags of `~r & mask`.** So NZ means the bit is **clear**. To branch when bit 7 of r is set (r negative), write `bit_i(r, 0x80); jmp(target, cc="NZ", neg=True)`.
- **`sb` sets carry on a borrow.** To add 1 to a bank-1 pair, write `sb(lo, 0xFF)` (= lo + 1), then `jmp(skip, cc="C")` past `sb(hi, 0xFF)`: carry is set when there was *no* overflow. Adding k is `sb(r, 256 − k)` (`ad` only works on bank 0). `sb r, 0` never borrows, which is handy for a page-aligned base with low byte 0.
- **`addm` / `adm_i` set carry on overflow**, the usual way round.
- **Logic ops fix carry** (AND, XOR, shifts by 4 or 8 clear it; OR, NAND and `inv` set it). Register moves (`movrr`, `movrr0`, `ld`, `ld0`, array moves) leave the flags alone: `src/exec.pas` clears the flags only when the operation is not `OpLd`. So you can test carry after a move, but not after an AND. (The reference's pitfall table is more cautious than this.)
- **Rotates through a stale carry.** `shl` / `shr` / `shl16` / `shr16` in `asm.py` find the shortest `swp` / `rou` / `rod` sequence that gives the right answer whatever the incoming carry, then mask once. That's cheaper than clearing carry first. The flags afterwards are not those of a plain shift.

### Memory access

- **Table lookup:** `ld_ro(dst, off)` reads I0 + bank-0 `off` into bank-1 `dst` in 18 cycles and leaves I0 alone, so several lookups into one table cost one `ldw`. With page-aligned tables and I0's low byte already 0, switch tables by loading only the high byte: `ld($78, TABLE >> 8)` (the same 10 cycles as `ldw`, but `$38` keeps its value). LOG and EXP use this.
- **Fields of a record:** `ld_io(dst, i, off)` / `st_io(src, i, off)` read or write the byte at pointer + imm8 (bank 0, 18 cycles), with the pointer unchanged. `ldm_io` / `stm_io` move up to 8 bytes the same way. Point once at a record and read its fields, instead of stepping the pointer between them.
- **RAM scalars:** `ld8` / `st8` (`ldw` + one-register `ldm` / `stm`) cost 28. The optimiser can keep hot scalars in registers instead (`promote`, below), which turns each access into a 10-cycle move.
- **Block copy:** `bup` copies from IX+ to IZ+ until IX equals IY, at about 16 cycles a byte with no loop overhead. `ldm` 8 + `stm` 8 is 86 for 8 bytes, plus the loop.

### Computed jumps and table dispatch

- `ijmp(lo, hi)` jumps to bank-0 `lo` : bank-1 `hi` (12 cycles). The pattern in `doom/native.py` (LOG and EXP) is:
  1. Put a routine's variants (for example "shift by n") as straight-line endings inside **one page**, using `in_page(a, n)` to pad.
  2. Keep a 256-byte table of their low bytes.
  3. Load the low byte with `ld_ro`, and patch the page into the `ld` before the `ijmp` once it's known.
  4. Build the table from the final labels after assembly: `log_tables`, `exp_tables`.
- **Fold range checks into the table.** EXP used to test its exponent for negative and too-large values before dispatching. With a 256-entry table indexed by the whole exponent byte (16..127 → the saturated ending, 128..255 → the zero ending) the tests went, and every EXP call got cheaper (PR #288: pose 237 from 2.145M to 2.109M cycles).
- **Short-cut the common case with a table.** LOG of a value under 256 is two `ld_ro` lookups (the integer part from LLZ, the fraction from a 256-byte table), with no normalising shift (PR #289: 9–23k cycles a frame).
- A computed jump costs the table lookup (18), the moves into the jump registers and the `ijmp` (12), about 50 cycles in all. A short shift loop or a two-case branch can be cheaper. Measure before adding one.

### Calls and branches

- `cal` plus `rtn` is 28 cycles. A `cal X; rtn` pair becomes `jmp X` (the optimiser does this).
- There are conditional calls (`cal(target, cc)`), so `jcc L; cal X; L:` becomes one call on the opposite condition (also done by the optimiser).
- A conditional jump costs 10 whether taken or not. The jumps are absolute (3 bytes), and there are no relative branches.

### Streaming to the LCD

- The final XOR fill (`FINISH`) works on the LCD's own byte order. For each band:
  1. Load 8 column bytes with one `ldm` from the difference bitmap.
  2. Chain them with `xorrr` (each register XORed with the previous, through `$1D`) to make the running prefix.
  3. Send them straight to the LCD with one `stlem`.

  There's no separate fill pass and no second buffer.

## The optimiser: `tools/nmopt.py`

`nmopt` decodes the assembler's emitted bytes back into instructions, using the emulator's own decode table (`tools/nm320.py`). It gives each instruction the registers it reads and writes, whether it touches the flags, and how control leaves it (from `src/exec.pas`). On top of that it builds:

- **Whole-program liveness:** interprocedural and context-insensitive. A routine's returns are live with whatever is live after any call to it.
- **Index-register values:** the known value of each index register, forward through each routine. A call keeps the ones its callee never writes.
- **RAM forwarding:** which registers hold which RAM bytes.
- **Known constants and carry:** the constants each register holds, and the carry, tracked per edge so a branch on C knows C on each side.

It then rewrites the instruction list and emits every segment again, moving labels and fixups with their instructions. It repeats the passes until nothing changes.

### Passes

| Pass | What it does |
| --- | --- |
| `promote` | Keeps declared RAM scalars in registers nothing else uses (6 in bank 0, 6 in bank 1); each access becomes a move. |
| `bounce-test` | A copy through `$1D` then `an` / `sb` / `xr` / `ad` / `or` on the copy, with the copy dead after: becomes the flags-only test of the original (`TAN`, `TSB`, ...), one instruction instead of three. |
| `copyprop` | After `t ← x` through `$1D`, later reads of `t` as a bank-1 second operand read `x` instead, and the copy goes. |
| `coalesce` | After `t ← x` through `$1D` with `x` dead after: `t` is renamed `x` until `t` dies (straight-line code; each rewrite is checked by decoding it again), and the copy goes. |
| `memfwd` | A one-byte load of a RAM byte that a register already holds becomes a move, or nothing. |
| `dce` | Removes instructions whose only effects are register or flag writes that nothing reads. |
| `ldw` | Removes an `ldw` whose index register already holds that value. |
| `cprop` | Removes a load of a constant a register already holds, and a carry clear when carry is already known to be clear. |
| `peephole` | `ld r, 0` → `byu`; two `ld` of one constant → `ldm_fill`; aligned move runs → one array move; byte add + carry jump + byte add → `adm_i` / `sbm_i`; `ld r, k; ldw; stm r` → `ldw; st_imm`; two adjacent one-register `ldm` / `stm` → one; `jcc` over `jmp` → inverted `jcc`; `jcc` over `cal` → conditional call; `cal X; rtn` → `jmp X`; a jump to the next instruction goes; `clc` before a rotate → `byu` on a dead scratch register. |

Each rewrite is guarded by liveness and checked by decoding the replacement bytes. Passes that delete something made redundant by an earlier definition (`ldw`, `cprop`) run in a different round from `dce`. Otherwise each could delete one of a pair and leave neither.

What each pass bought on the renderer (9 profile poses, cycles):

| Step | Cycles |
| --- | --- |
| `NMOPT=off` | 8.68M |
| `bounce-test`, `ldw` | 8.50M |
| + `copyprop`, `memfwd`, `dce` | 8.30M |
| + `coalesce` | 8.27M |
| + `promote` | 8.19M |
| + `peephole`, `cprop` | 8.06M |
| + aligned registers and the move-run peephole | 7.76M |

### Using it

`freezonenative.code_blobs` runs it:

```python
spec = os.environ.get("NMOPT", "all")       # off / 0 / none skips it; a comma list picks passes
a.nmopt_stats = nmopt.optimize(segs, a.labels["FRAME"], passes=ps, promote=PROMOTE)
```

- **`NMOPT=off`** builds without it. A comma list such as `NMOPT=promote,bounce-test,ldw` runs only those passes. To find which pass breaks something, drop one pass at a time and compare pixels (that's how a suspected optimiser fault can be ruled out quickly). The main segment may not fit without the optimiser, because it shrinks the code.
- **`a.nmopt_stats`** counts what each pass did; `nmopt.DIAG` counts why candidates were rejected, which helps when tuning a pass.

### Rules for code that goes through the optimiser

- **The frozen prefix.** Everything in the first segment before the label passed as `frozen_end` (`FRAME` in freezonenative: the start-up code and the math library, with its page-aligned endings) is decoded, so the optimiser knows what those routines read and write, but it is never changed or moved. Code that depends on its own address (endings that must share a page, computed-jump targets in a table) belongs there, or its tables must be built from the final labels after optimisation.
- **Don't compute addresses with `_here()`** in code outside the frozen prefix: instructions move. Use labels, and make `ldw` take a label.
- **Data inside code goes through `a.raw(...)`**, which records the span so the optimiser doesn't decode it as instructions (`native.in_page` pads that way).
- **Keep the `$1D` bounce convention** for bank-1 copies, and `$1C` for a staged bank-0 operand: the `copyprop`, `coalesce`, `bounce-test` and `memfwd` passes look for exactly those registers.
- **Promotion is a promise.** List in `PROMOTE` only RAM bytes that are accessed at constant addresses and never through a computed pointer (freezonenative lists 12, hottest first). The optimiser checks every access it can see, and refuses any byte with an index register pointing near it being read as data. A computed pointer it can't see is your responsibility.
- **Leave the home registers free:** `$15`, `$2A`, `$2B`, `$3B`, `$3C`, `$3D` in bank 0 and `$71`, `$76`, `$77`, `$7B`, `$7C`, `$7D` in bank 1 are where promoted scalars go (only those no instruction uses are taken). `$3E` and `$7E` are the optimiser's scratch for same-bank moves and must never be used: it asserts that.
- **Unknown instructions are barriers.** An instruction the decoder can't model is treated as reading everything, which pessimises liveness for much of the program through the context-insensitive returns. One unmodelled LCD transfer once made every register live through `FINISH`. LCD transfers are now modelled; if you add a new kind of instruction, add its semantics to `nmopt.semantics()`.
- **Check with pixels.** Every pass was validated by comparing rendered frames with `NMOPT=off`, over 17 poses, and they were identical. Do the same after changing a pass.

## Lessons from the renderer

- **Measure the anatomy before optimising a routine.** Per-address cycle counts (fxbench's `PROF`) showed that about 70% of LOG's and EXP's cost was entry and dispatch, not the shifting. That made folding the range checks into the table, and the 8-bit LOG table, the right moves.
- **Housekeeping dominates.** Before the optimiser, about half of a frame was moving data around: bank-1 copies through `$1D` 14%, other moves 11%, RAM scalars through a fresh pointer 9%, index setup 8%, calls 4%, loading constants 4%. Register layout (alignment) and the optimiser attack exactly that.
- **A new representation must remove work, not just move it.** Holding values as exponent and mantissa bytes made a log-domain add exact and cheap to finish (`e·256 + LOGM[m]`). But aligning the two mantissas still needed a variable shift, which costs the same dispatch the change was meant to save, and the result broke even. Count the instructions of the whole chain before building it.
- **Write the Python model first** (exact integer arithmetic, same tables), then compare native frames with it pixel by pixel (`nat_edge`-style). Unit-test a new routine on the emulator against the model before putting it in a frame: a wrong-way `bit_i` branch is obvious in a 40-case test and baffling in a full frame.
