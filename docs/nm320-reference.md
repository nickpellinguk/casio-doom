# NM-320 (Casio fx-7000G CPU): a practical programmer's reference

As of 3 December 2026. A copy of the living reference doc kept in Claude Docs.

## Overview

The fx-7000G's CPU is a NEC µPD1007-family core, called the NM-320 in Piotr Piatek's emulator: a register-rich, block-oriented calculator chip with no multiply or divide. You program it by replacing the calculator's external ROM, which the CPU executes directly; its internal masked ROM cannot be changed.

- **Clock:** about 910 kHz in the emulator's default setting. Most instructions take 10 cycles, so expect roughly 90,000 instructions a second.
- **Getting control:** the internal ROM boots, runs a few bytes of Casio code in the external ROM, then calls an idle loop. A 3-byte jump patched into that loop (rom1 offset `$7138`) sends the CPU to your code at `$1800`, and it never returns.
- **What this reference is based on:** the emulator's own decode tables and register decoders, and the instruction costs and behaviour measured while building two games (Frak! and a Doom-style renderer) on it. It is not from a NEC datasheet, so the instruction names are this project's own.
- **The toolchain:** a Python assembler (`tools/asm.py`) that self-checks every encoding against the emulator's decoders, 16-bit helper macros (`frak/mac.py`), and `fxbench`, a scriptable build of the emulator for testing, timing and profiling.

Everything here has been exercised in the emulator; nothing has been run on a real calculator.

## Memory map

The CPU sees a 64K address space in which the program counter below `$1800` fetches from the internal masked ROM, and everything else comes from the external ROM (`rom1`) or RAM. Your code therefore starts at `$1800`.

| CPU address | What is there | Notes |
| --- | --- | --- |
| `$0000–$17FF` (as code) | Internal masked ROM | 3-byte instruction words, separate instruction space; can't be changed |
| `$0000–$17FF` (as data) | External ROM, offsets `$0000–$17FF` | readable as data with index registers; good for tables |
| `$1800–$3FFF` | External ROM, offsets `$1800–$3FFF` | code (byte-packed, 1–3 byte instructions) or data |
| `$4000–$5FFF` | RAM, 8K (FX-8000G) | mirrored at `$6000–$7FFF` and `$C000–$FFFF`; the fx-7000G is taken to have 2K, seen four times (`BENCH_RAM2K=1`) |
| `$8000–$BFFF` | External ROM, offsets `$4000–$7FFF` | code or data; note the offset of `$4000` between CPU address and file offset |

**Casio firmware you must keep** (emulator boot path, verified by blanking everything else): rom1 offsets `$5FD0–$5FFF`, `$6070–$609F` and `$7120–$713F`, which are CPU `$9FD0`, `$A070` and `$B120`. The last holds the idle-loop hook at offset `$7138`: `$70 $18 $00` (jump to `$1800`). Everything else in the external ROM is free for your own use, at the cost of the calculator no longer working as a calculator.

**RAM:** the CPU's call stack lives in RAM, wherever the firmware left the stack pointer (probably near the top of RAM). Keep large buffers below about `$5E00` to stay clear of it. Nothing else in RAM needs preserving once your code has taken over.

## Register model

The CPU has 128 one-byte registers, `$00–$7F`, split into bank 0 (`$00–$3F`) and bank 1 (`$40–$7F`). Most instructions fix which bank each operand comes from, and that rule shapes nearly all code on this chip.

**Pointer pairs.** Eight 16-bit pairs are formed from one bank-0 register (low byte) and one bank-1 register (high byte):

| Pair | Low byte | High byte | Use |
| --- | --- | --- | --- |
| I0 (IX) | `$38` | `$78` | index for block loads (`ldm`), table lookups |
| IY | `$39` | `$79` | index for block loads |
| IZ | `$3A` | `$7A` | index for stores (`st_inc`, pre-increment) |
| V3 | `$3B` | `$7B` | general use as a 16-bit pair; **not** an index register (see below) |
| V2 | `$3C` | `$7C` | as above |
| V1 | `$3D` | `$7D` | as above |
| V0 | `$3E` | `$7E` | as above |
| SP | `$3F` | `$7F` | **stack pointer: never write these** |

Because the halves sit in different banks, setting or adjusting a pointer costs several instructions.

**Only I0, IY and IZ can index memory.** Every memory instruction (`ldm`, `stm`, `st_inc`, `ld_ro`, `ldm_ro`) takes a 2-bit index field, and the value 3 selects the stack pointer SP (with the memory page forced to 0), not V3 (`Ireg` in the emulator's `exec.pas`). So `ldm(..., ireg=3)` reads from, and moves, the stack pointer: the next `rtn` then jumps somewhere random.

**Flags.** One flag register holds carry (`$80`), H, V, NZ (non-zero, `$10`), UZ (upper nibble zero, `$08`) and LZ (lower nibble zero, `$04`). Conditional jumps and calls test one flag, in either sense. Logic ops fix carry whatever it was: AND, XOR, bit-clear and the 4- and 8-bit shifts (`diu`, `did`, `byu`, `byd`) always clear it; OR, NAND and `inv` always set it. That is the cheap way to clear or set carry. `pstfl` loads the whole flag register from a register, for when every flag must be set at once (for example carry from a sign).

**Which bank each instruction uses:**

| Instruction | Destination | Source |
| --- | --- | --- |
| `ld` imm / `ld0` imm | bank 1 / bank 0 | immediate |
| `movrr` / `movrr0` | bank 1 / bank 0 | bank 0 / bank 1 |
| `addrr`, `subrr`, `andrr`, `orrr`, `xorrr` | bank 1 | bank 0 |
| `ad` imm | bank 0 | immediate |
| `sb`, `an`, `xr` imm | bank 1 | immediate |
| `an0` imm | bank 0 | immediate |
| `addm` / `subm` (multi-byte) | bank 1 run | bank 0 run, same low 3 bits |
| `rou`, `rod`, `inv` | the register named | (not every bank-0 register is encodable) |
| `st_inc` | memory | bank 1 |
| `ldm` | either bank (chosen) | memory |

**Ports** are reached with `pst` (write) and `gst` (read), not as registers: KO (keyboard strobe out), KI (keyboard in), IE and IF (interrupt enable and flags). Writes to the LCD controller go through `stlem` and `stlom`.

## Instruction set

The instructions below are the subset this project uses; names are the assembler's method names. In external ROM every instruction is 1–3 bytes, and most cost 10 cycles. Cycles were measured in the emulator (10 copies in a loop, `tools/ibench.py`); blank means not measured, but expect about 10.

| Group | Assembler call | Effect | Bytes | Cycles |
| --- | --- | --- | --- | --- |
| Load | `ld(r, n)` | bank-1 `r` = `n` | 3 | 10 |
| Load | `ld0(r, n)` | bank-0 `r` = `n` | 3 | |
| Load | `ldw(i, nnnn)` | pointer pair `i` (0 = I0, 1 = IY, 2 = IZ) = 16-bit value | 3 | |
| Move | `movrr(d, s)` | bank-1 `d` = bank-0 `s` | 3 | 10 |
| Move | `movrr0(d, s)` | bank-0 `d` = bank-1 `s` | 3 | |
| Arithmetic | `addrr(d, s)`, `subrr(d, s)` | bank-1 `d` += / −= bank-0 `s`; sets carry | 3 | |
| Arithmetic | `ad(r, n)` | bank-0 `r` += `n` | 3 | |
| Arithmetic | `sb(r, n)` | bank-1 `r` −= `n`; sets flags (carry = borrow) | 3 | 10 |
| Arithmetic | `addm(d, s, n)`, `subm(d, s, n)` | n-byte add / subtract with carry, bank-1 run `d` ±= bank-0 run `s` | 3 | 14 (n = 2) |
| Logic | `andrr`, `orrr`, `xorrr` `(d, s)` | bank-1 `d` op= bank-0 `s` | 3 | 10 |
| Logic | `an(r, n)`, `xr(r, n)` | bank-1 `r` AND / XOR `n`; sets NZ | 3 | 10 |
| Logic | `an0(r, n)` | bank-0 `r` AND `n` | 3 | |
| Logic | `inv(r)` | one's complement; sets carry | 2 | 4 |
| Shift | `rou(r)`, `rod(r)` | rotate left / right through carry, one bit | 2 | 4 |
| Shift | `biu(r)` | shift left one bit, 0 in; carry = old bit 7 | 2 | 4 |
| Shift | `diu(r)`, `did(r)` | shift left / right 4 bits, 0 in; clears carry | 2 | 4 |
| Shift | `byu(r)`, `byd(r)` | byte shift of one register: sets it to 0; clears carry | 2 | 4 |
| Shift | `swp(r)` | swap nibbles; changes no flags | 2 | 4 |
| Arithmetic | `cmp(r)` | negate (0 − `r`); carry set unless `r` was 0 | 2 | 4 |
| Arithmetic | `cmpb(r)`, `mtb(r)` | BCD negate / BCD double | 2 | 4 |
| Flags | `pstfl(r)` | flag register = bank-1 `r` | 2 | |
| Flags | `clc()` | clear carry: `an $5F,$FF`; `$5F` unchanged | 3 | 10 |
| Flags | `stc()` | set carry: `inv $5F`; inverts `$5F` | 2 | 4 |
| Memory | `ldm(a, b, ireg, bank1)` | load registers `a..b` (up to 8) from pointer `ireg`, post-increment | 3 | 18 (1 reg), 46 (8) |
| Memory | `ld_ro(d, off, ireg)` | bank-1 `d` = byte at pointer `ireg` + bank-0 `off`; the pointer is unchanged | 3 | 18 |
| Memory | `ldm_ro(d, off, n, ireg)` | bank-1 run `d..` = `n` bytes at pointer + bank-0 `off` (the run `off..off+n-1` only sets the count) | 3 | 46 (n = 8) |
| Logic | `andm`, `orm` `(d, s, n)` | n-byte AND / OR, bank-1 run `d` op= bank-0 run `s` (same alignment rules as `addm`) | 3 | 38 (n = 8) |
| Logic | `andm0`, `orm0` `(d, s, n)` | the same with the banks swapped: bank-0 run `d` op= bank-1 run `s` (opcodes `$1C`/`$1E`) | 3 | 38 (n = 8) |
| Logic | `xrm`, `nam` `(d, s, n)` | n-byte XOR / NAND, bank-1 run `d` = `d` op bank-0 run `s` (opcodes `$17`/`$15`; NAND is `~(d & s)`, not AND-NOT) | 3 | 38 (n = 8) |
| Logic | `xrm0`, `nam0` `(d, s, n)` | the same with the banks swapped: bank-0 run `d` op= bank-1 run `s` (`$1F`/`$1D`) | 3 | 38 (n = 8) |
| Shift | `byum(first, last)` | shift a register run up one byte: each register takes the old value of the one below, `first` gets 0 (`$E3`; `$EB` for bank 0) | 3 | 38 (8 regs) |
| Shift | `bydm(first, last)` | shift a run down one byte, walking from the higher `first` to the lower `last`; `first` gets 0 (`$F3`/`$FB`) | 3 | 38 (8 regs) |
| Shift | `dium(first, last)`, `didm(first, last)` | shift a run up / down one nibble, as one little-endian number (`first` is its low byte for `dium`, its high byte for `didm`); 0 shifted in (`$E5`/`$F5`, bank 0 `$ED`/`$FD`) | 3 | 38 (8 regs) |
| Shift | `roum(first, last)`, `rodm(first, last)` | rotate a run left / right one bit through carry, the same byte order (`$E7`/`$F7`, bank 0 `$EF`/`$FF`) | 3 | 38 (8 regs) |
| Arithmetic | `addm0`, `subm0` `(d, s, n)` | n-byte add / subtract with the banks swapped: bank-0 run `d` ±= bank-1 run `s` (opcodes `$1A`/`$1B`) | 3 | 14 (n = 2) |
| Compare | `tsbm(d, s, n)`, `tsbm0(d, s, n)` | flags of bank-1 `d` − bank-0 `s` (or bank-0 − bank-1), nothing stored; carry = `d` < `s` (`$33`/`$3B`) | 3 | |
| Memory | `stm(a, b, ireg, bank1)` | store registers `a..b` at pointer `ireg`, pre-increment | 3 | 8 + 4 per register |
| Memory | `st_inc(r, 2)` | pre-increment IZ, store bank-1 `r` | 2 | 16 |
| Control | `jmp(target, cc, neg)` | absolute jump, optionally if a flag is set (or clear, `neg=True`) | 3 | 10 (taken) |
| Control | `cal(target, cc)` | absolute call | 3 | |
| Control | `rtn()` | return | 1 | |
| Control | `ijmp(lo, hi)` | jump to the address in bank-0 `lo` : bank-1 `hi` | 3 | |
| I/O | `pst(port, n)` | write port KO / IF / AS / IE | 2 | |
| I/O | `gst_ki(r)` | bank-1 `r` = keyboard input | 2 | |
| LCD | `stlem(a, b, CMD or DAT)` | send registers `a..b` to the LCD, 2 nibbles each | 3 | 70 (8 regs) |
| LCD | `stlom(a, b, ctrl)` | send the low nibble of each register | 3 | |

### The 4-cycle instructions

In external ROM each instruction byte costs 2 cycles, and most kinds of instruction then add more (`exec.pas`). The only ones that add nothing are the two-byte single-register ops below, so 4 cycles is the floor. Each has a bank-1 and a bank-0 opcode (the bank-0 one is the first byte + 8); the helpers pick it from the register. "Bit 7" means the second opcode table (second byte bit 7 set). Measured from `$5A` with carry set and with it clear:

| Opcode (bank 1 / bank 0) | Helper | Effect | `$5A` becomes | Carry after |
| --- | --- | --- | --- | --- |
| `$E6` / `$EE` | `rou` | rotate left through carry | `$B4` (`$B5` if carry was set) | old bit 7 |
| `$F6` / `$FE` | `rod` | rotate right through carry | `$2D` (`$AD`) | old bit 0 |
| `$E4` / `$EC`, bit 7 | `biu` | shift left 1, 0 in | `$B4` | old bit 7 |
| `$E5` / `$ED`, bit 7 | `diu` | shift left 4 | `$A0` | clear |
| `$F5` / `$FD`, bit 7 | `did` | shift right 4 | `$05` | clear |
| `$E3` / `$EB`, bit 7 | `byu` | byte shift up: register becomes 0 | `$00` | clear |
| `$F3` / `$FB`, bit 7 | `byd` | byte shift down: register becomes 0 | `$00` | clear |
| `$E0` / `$E8`, bit 7 | `swp` | swap nibbles | `$A5` | unchanged (no flags touched) |
| `$F0` / `$F8` | `inv` | invert every bit | `$A5` | set |
| `$E0` / `$E8` | `cmp` | negate, 0 − x | `$A6` | set unless x = 0 |
| `$E4` / `$EC` | `cmpb` | BCD negate | `$40` | set unless x = 0 |
| `$E6` / `$EE`, bit 7 | `mtb` | BCD double, x + x | `$1A` | from the add |

Uses: `byu r` zeroes a register for 4 cycles (`ld r, 0` is 10) and clears carry; `byu`, `byd`, `diu` or `did` on a spare register clear carry in 4 (`clc()` is 10 but keeps `$5F`); `inv` sets it in 4; `biu` is a true shift left with no stale carry (`clc` + `rou` costs 14); `swp` is the only instruction here that leaves every flag alone.

Every n-register run (`ldm`, `stm`, the array ALU ops, the shifts) stays inside one aligned group of eight registers: stepping from one register to the next wraps the low three bits (`exec.pas` `NextReg`), so a run that would cross a multiple of 8 wraps to the start of its group instead. The array ALU ops also pair `d` and `s` registers with the same low three bits. `tools/optest.py` checks the XOR, NAND, shift and rotate encodings on the emulator.

There are no relative branches, no multiply or divide, no same-bank register move, and no OR-immediate. Condition codes for `jmp` and `cal` are `"C"`, `"NZ"`, `"UZ"`, `"LZ"`, `"V"` and `"H"`.

**Descending loads are not a reversed block move.** `ldmd` (LDM with post-decrement, `$B4`) does not load an 8-register run from 8 descending addresses in the emulator: probed with `$50..$57` from `$4407`, it filled only `$50` and `$57` and left the pointer 2 lower. The decrementing STM form (`$96`) is similarly irregular. To reverse bytes, load forwards with `ldm` and store the registers back one at a time with `st_inc` (`demo/nframe.py`, the pump rays).

**Undecoded opcodes.** The emulator's decode table (Piotr Piatek's) leaves `$0EA`, `$1E1`, `$1E9` and `$1EA` unsupported and runs `$0FA` and `$1FA` as NOP. In those rows bit 3 of the opcode makes no difference elsewhere, so `$0EA`/`$1EA` are probably twins of BUP (`$0E2`/`$1E2`) and `$0FA`/`$1FA` twins of BDN (`$0F2`/`$1F2`). `$1E1`/`$1E9` sits where the pattern of the neighbouring rows suggests an 8-byte form of SWP (a nibble swap across a run). This is a guess from symmetry; only real hardware can confirm it.

### Terminology for the multi-register instructions

Many instructions act on a run of up to 8 registers (or bytes of memory) at once. They are not SIMD in the usual sense: one instruction covers the whole run, but the chip works through it a byte at a time, so the cost grows with the length (about 6 + 4n cycles for an n-byte run). Three established terms cover them:

- **Temporal SIMD** ("SIMD in time"): `andm`, `orm`, `xrm`, `nam` and their bank-swapped forms apply one operation to each byte independently, one after another. Classic vector machines (the Cray-1, the CDC STAR-100) worked this way, as against the *spatial* SIMD of packed instruction sets such as SSE or NEON, where the lanes run side by side.
- **Digit-serial arithmetic**: `addm`, `subm` and the run shifts and rotates (`dium`, `didm`, `rodm` and kin) pass a carry or shifted bits from each byte or nibble to the next, treating the run as one long number. This is how calculator chips traditionally did multi-digit BCD arithmetic; HP's Saturn, which acts on a selected field of nibbles within a 64-bit register, is the best-known example.
- **Block (string) instructions**: `ldm`, `stm` and `stlem` move a run between registers and memory or the LCD, like the Z80's `LDIR` or the x86's `REP MOVS`.

In this project "SIMD-style" usually means the first group: an 8-byte AND or OR mask over a whole column group in one instruction.

## The Python assembler

Code is written as Python calls on an `Asm` object, one call per instruction, then assembled into bytes. Every operand encoding is checked against the emulator's own decoders as it is emitted, so an operand the instruction can't encode raises an error in Python instead of producing a wrong byte.

```python
import sys; sys.path.insert(0, "tools"); sys.path.insert(0, "frak")
from asm import Asm, CMD, DAT
from mac import *

a = Asm(0x1800)                  # origin: where the code will sit
a.pst("IE", 0)                   # interrupts off
a.ldw(2, 0x5000 - 1)             # IZ = buffer - 1 (stores pre-increment)
a.ld(0x56, 0); a.ld(0x5E, 95)    # value 0, counter 95
a.label("clr")
a.st_inc(0x56, 2)                # *(++IZ) = 0
a.sb(0x5E, 1); a.jmp("clr", cc="NZ")
a.label("halt"); a.jmp("halt")
code = a.assemble()              # bytes; a.labels maps names to addresses
```

**Labels** are strings, defined with `a.label(name)` and resolved at `assemble()`, so forward references work. A jump or call target may also be a plain integer address. That is how separately assembled blocks call each other; when two blocks reference each other, assemble twice and feed the first pass's `labels` into the second.

**Building a ROM:** copy the stock ROM files, write your blobs into `rom1.bin` at their offsets, and patch the hook at offset `$7138` with `70 18 00`. `doom/native.py` has a `make_rom()` that does this, blanks the unused firmware and checks blobs don't overlap.

**Helper macros** (`frak/mac.py`) cover the 16-bit work the CPU lacks. They operate on bank-0 register pairs (low byte first) and use bank-1 `$40–$47` and `$57` as scratch:

| Macro | Effect | Approx. size |
| --- | --- | --- |
| `ld16(a, r, v)` | pair `r` = 16-bit constant | 6 bytes |
| `mov8(a, d, s)` / `mov16(a, d, s)` | bank-0 to bank-0 copy (via bank 1) | 6 / 12 bytes |
| `add16(a, d, s)` / `sub16(a, d, s)` | pair `d` ±= pair `s` | 15 bytes |
| `add16i(a, d, v, k)` | pair `d` += constant, using pair `k` as a temporary | 21 bytes |
| `cmp16(a, x, y)` | carry = `x` < `y` (unsigned) | 9 bytes |
| `test8(a, r, mask)` | zero flag from `r` AND `mask` | 6 bytes |
| `neg8(a, d, s)`, `sext(a, d, s)` | negate a byte; sign-extend a byte to a pair | |
| `L(prefix)` | a fresh unique label name | |

The macros are convenient but bulky: on the Doom renderer they accounted for most of the code size, and hand-written byte operations were often a third of the size.

## Common idioms

These patterns recur in all the code in this project; each shows the assembler calls.

- **Copy within bank 0:** there is no same-bank move, so hop through a bank-1 scratch register: `a.movrr(0x57, src); a.movrr0(dst, 0x57)` (this is `mov8`).
- **Add a constant to a bank-1 register:** only subtract-immediate exists on bank 1, so add `n` as `a.sb(r, 256 - n)`. Bank 0 has `ad` instead.
- **Clear or set carry:** `a.an(r, 0xFF)` clears it without changing `r` (`clc()`, 10 cycles; `xr r,0` works too). `a.inv(r)` on a spare register sets it (`stc()`, 4 cycles); `inv` twice (8 cycles) or `orrr(r, r)` (10) set it and leave `r` unchanged. All of these also rewrite the zero flags. Carry is often already clear after an AND, XOR or shift.
- **Arithmetic shift right of a signed value:** keep the sign in a bank-1 register as `$80` or `0`, and before each rotate copy it into the flags so carry equals the sign: `a.pstfl(sign); a.rod(hi); a.rod(lo)`.
- **Multi-byte add:** put the operands in runs whose addresses share their low 3 bits, for example bank-1 `$50–$52` and bank-0 `$00–$02`, then one `a.addm(0x50, 0x00, 3)` adds 24 bits with carry.
- **Table lookup:** set I0's low byte to the index and its high byte to the table's page, then load one register: `a.movrr0(0x38, idx); a.ld(0x78, TABLE >> 8); a.ldm(0x56, 0x56, ireg=0, bank1=True)`. Page-aligned tables avoid any carry handling. When the index is already in bank 0 and the pointer can stay on the table, `a.ld_ro(0x56, idx)` does the lookup in one 18-cycle instruction instead of 28.
- **Store at an address:** IZ pre-increments, so point it one byte below the target: `a.ldw(2, addr - 1); a.st_inc(r, 2)`. When the low byte is `$00`, "one below" is on the previous page.
- **Streaming copy:** `ldm` 8 registers then `st_inc` or `stlem` them; both pointers auto-increment and carry into the high byte.
- **Read a key:** strobe a keyboard row, read the input port, test a bit: `a.pst("KO", 0x44); a.gst_ki(0x45)` then copy and test. Left, right, up and down are bits `$08`, `$10`, `$20` and `$40` on strobe `$44`; AC is `$01` on `$41`; EXE is `$08` on `$42`; SHIFT is `$01` on `$42`. The digits: 7, 8, 9, 4, 5, 6 are `$01`, `$02`, `$04`, `$08`, `$10`, `$20` on `$81`; 1, 2, 3 are `$01`, `$02`, `$04` on `$82`.
- **Draw to the LCD:** select the controller half with a 3-register command (`stlem(.., CMD)`), then stream 8 bytes per `stlem(0x48, 0x4F, DAT)`. Each LCD byte is one column of 8 rows, rows 0–3 in the low nibble and 4–7 in the high nibble, most significant bit first. Bands 0–3 and 4–7 are separate controllers.
- **Indirect call:** call a 3-byte stub that does `ijmp(lo, hi)` to an address held in a register pair; the target's `rtn` then returns to the caller.
- **Signed 16-bit compare:** subtract and test the sign of the result's high byte, which is valid while both values are within ±16,384.

## Pitfalls

Each of these caused a real bug in this project, usually a silent one.

| Rule | What goes wrong otherwise |
| --- | --- |
| Never write `$3F` or `$7F` | They are the stack pointer; the next `rtn` jumps somewhere random, often restarting your program |
| Never pass `ireg=3` to a memory instruction | Index 3 is the stack pointer, not V3: the access uses and moves SP, and the next `rtn` goes astray |
| Check the bank of every operand | `movrr(d, s)` reads bank 0 even if you meant a bank-1 `s`: reading `$51` actually reads `$11` |
| `ldm` ranges must stay inside one 8-register block (`$48–$4F`, not `$4C–$53`) | The encoding doesn't exist (the assembler refuses) |
| `addm`/`subm` operands must share their low 3 bits, and stay inside an 8-register block | The assembler refuses; plan register layouts so pairs line up |
| Not every bank-0 register can be rotated | `rou`/`rod` on some bank-0 registers has no encoding; shift in bank 1 and copy back |
| Moves and logic can clear carry | Test carry immediately after the instruction that sets it, before any move |
| `stc()` inverts `$5F` | Don't keep a counter in `$5F` (or pass another spare register) |
| `ldm` post-increments and carries into the high byte | Reading entry `$FF` of a table moves the pointer to the next page; reset the page before reusing it |
| `st_inc` pre-increments | Point IZ one byte before the target, and handle the low byte wrapping from `$00` |
| Subroutines share scratch registers | A routine that uses `$1C–$1E` or `$40–$47` (all the 16-bit macros do) destroys values you kept there across the call |
| Document which registers each routine clobbers | Most bugs here were one routine's temporary overwriting another's long-lived value |
| Count call depth | The stack lives in RAM; keep big buffers well below where the firmware left it |

If you generate assembler code from Python, don't leave placeholder statements on a line: the earlier calls on that line still emit instructions.

## Strengths, weaknesses and performance

The NM-320 is fast at moving blocks of bytes and slow at general-purpose arithmetic, so the winning strategy is to turn computation into table lookups and streamed copies.

**Strengths**

- **128 registers:** most working state stays out of RAM.
- **Block moves:** `ldm` loads 8 bytes for 46 cycles and `stlem` sends 8 to the LCD for 70, four to five times cheaper per byte than single loads.
- **Multi-byte arithmetic:** one `addm` adds 16, 24 or 32 bits with carry once operands are aligned.
- **Direct LCD and keyboard access:** no waiting on the display; a key row is one strobe and one read.
- **Conditional calls and jumps** on any flag, in either sense.

**Weaknesses**

- **Poor code density:** about 2–3 times the size of equivalent 6502 code. A 16-bit copy is 4 instructions (12 bytes); every jump is 3 bytes; there are no relative branches.
- **Bank restrictions:** add-immediate only on bank 0, subtract-immediate only on bank 1, no same-bank moves. Values shuttle between banks constantly.
- **No multiply or divide:** use tables (quarter squares, logs) or shift-and-add. A 16×16 shift-and-add multiply costs about 2,000 cycles.
- **Pointer halves in different banks:** pointer arithmetic is slow and verbose.
- **One-bit shifts only:** a shift by 6 is 12 instructions.
- **No data stack:** save and restore by hand.

**What things cost** (emulator, 910 kHz):

| Operation | Cycles |
| --- | --- |
| Typical instruction | 10 |
| 16-bit add or move via macros | 40–70 |
| 8×8 multiply by quarter-square tables (1K of tables) | about 520 |
| 8.8 log or antilog with table normalisation | about 410 |
| Clear a 760-byte screen buffer with `st_inc` | about 27,000 (a simple loop) |
| Copy a full screen to the LCD (96 × 8 bytes) | about 12,000 |

**Guidance from building a game engine on it**

- Estimate in instructions, then multiply by about 10 cycles. Early cost models for this project were optimistic by up to 10× because they priced 16-bit glue as one operation.
- Pre-compute anything that depends on a small number of inputs, and look it up. A per-column wall table took column drawing from about 330,000 to about 100,000 cycles a frame.
- Keep inner loops in 8-bit arithmetic with biased values. Moving one loop from 16-bit to 8-bit cut its cost by two-thirds.
- Lay registers out so related values sit in one 8-register block: one `ldm` then fills them all.
- Profile before optimising: costs are spread thinly, and the obvious hot spot is often not where the time goes.

## Tooling and testing

All testing runs on `fxbench`, a scriptable, headless build of Piotr Piatek's emulator (`./build.sh` builds it, `build/fxbench -d <romdir> <script>` runs it). The ROM directory holds `rom0.bin`, `rom1.bin`, `charset.bin`, `ram.bin` and `register.bin`.

**Script commands** (one per line):

| Command | Effect |
| --- | --- |
| `wait MS` | run for that many emulated milliseconds |
| `press KEY ...` | press and release keys (for example `AC`, `EXE`, `LEFT`, `SHIFT`) |
| `hold MS`, `gap MS` | how long `press` holds a key, and the pause after |
| `scale N` then `shot FILE` | save the LCD as a PGM image at scale N |
| `record DIR MS` / `record off` | save a frame every MS milliseconds |
| `type TEXT`, `program FILE`, `init` | type keystrokes, enter a program listing, press the reset button |

**Measurement**, set by environment variables:

| Variable | Prints |
| --- | --- |
| `BENCH_A`, `BENCH_B` | `BENCH n`: cycles from the first time the CPU reaches address A to the first time it then reaches B |
| `BENCH_REGS=26,27,2F` | `REGS ...`: those registers' values at the end |
| `BENCH_RAM=5000,40` | `RAM ...`: that many RAM bytes from that address |
| `PROF=file` | cycles spent at every address, for profiling by label |

A typical script is `wait 2500`, `press AC` (powers on and reaches the hook), `wait 3000`, then `scale 1` and `shot out.pgm`.

**How this project tests native code**

1. Write the algorithm first as a Python integer model that does exactly the arithmetic the CPU will do (fixed point, same tables, same rounding).
2. Generate the native code with the assembler, build a ROM, run it, and compare the LCD screenshot with the model's image pixel by pixel.
3. For a mismatch, dump registers or RAM (`BENCH_REGS`, `BENCH_RAM`) at the end and compare intermediate values with the model; unit-test small routines (multiply, log) the same way.
4. Time with `BENCH_A`/`BENCH_B` around the code under test, and profile with `PROF` mapped onto the assembler's labels.

`tools/ibench.py` measures the cycle cost of single instructions, and `doom/native.py` is a complete worked example of the build, run and compare loop.
