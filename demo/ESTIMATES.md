# Native cycle and ROM estimates for the Euro demo

These estimates are for `euro.py` on the FX-7000G (NM-320 at about 910 kHz). They use the instruction costs in `docs/nm320-reference.md`, and the change counts are measured from the model's own frames. Treat them as estimates until each scene is built and benchmarked.

## Budget

| | |
| --- | --- |
| Frame time in the model | 75 ms (6 frames a beat, 133 bpm) |
| Cycles a frame | **about 68,000** |
| Send the full 768-byte screen to the LCD (`stlem`, 8 bytes at a time) | about 12,000 |
| Invert while sending, for the flashes (`xrm` per 8 bytes) | about +3,600 |
| Left for drawing | **about 52,000** |

The plan is to compose each frame in a 768-byte RAM buffer laid out like the LCD (8 bands × 96 columns), then send it in one pass.
- **Shake** is applied horizontally only. Starting the LCD send one or two columns over makes it free.
- **Vertical shake** would mean bit-shifting the whole screen across band boundaries (about 25,000 cycles), so it's dropped.

The beat engine (pattern lookup and decaying kick and snare levels) costs under 500 cycles a frame.

## Bytes that change per frame (measured from the model)

| Scene | Mean | 90th percentile | Max (flash) |
| --- | --- | --- | --- |
| tag | 210 | 719 | 768 |
| pump | 624 | 754 | 762 |
| break | 250 | 432 | 768 |
| scratch | 224 | 480 | 737 |
| invert | 327 | 414 | 768 |

These numbers are too high for delta updates stored as per-byte patch lists in ROM (about 3 bytes per change, so hundreds of kilobytes). Instead, each scene redraws only what moves, on top of a mostly static buffer. The buffer then always goes to the LCD whole.

## Primitive costs used below

| Operation | Cycles a byte |
| --- | --- |
| Straight copy, `ldm`/`stm` runs of 8 | about 11 |
| Opaque sprite copy, with columns walked by pointer | about 15 |
| Masked sprite (load source, mask and destination, AND, OR, store) | about 70 |
| Shift a 3-byte column by 0–7 bits at run time (`rodm` on the run) | about 60 a column |
| Set one pixel (address from table, OR bit from table) | about 80 a pixel |

Sprites are pre-rendered at their final vertical bit offset wherever the art allows, which avoids run-time shifting.

## Per-scene estimates

### Tag: the wild-style piece

| Work | Cycles |
| --- | --- |
| Erase the tagger: restore about 180 bytes of brick pattern (12-column period) | 3,000 |
| Tagger: body (2 bob heights) plus an arm at one of 8 angles, masked, about 180 bytes | 13,000 |
| Piece **sketch**: pixel-reveal events, about 14 a frame | 1,200 |
| Piece **fill/3D/shine**: swap in a stage image when the stage changes (360 bytes, masked to the fill line) | up to 5,000 |
| Spray mist: 16 pixels | 1,300 |
| LCD | 12,000 |
| **Total** | **about 31,000–36,000 (45–53%)** |

The piece is never computed on the calculator.
- **Sketch:** stored as an event list, about 1,000 outline pixels at 2 bytes each.
- **Fill, 3D and shine:** about 8 stage images at 360 bytes each.
- The fill's top-down wipe ANDs the next stage image with a row mask, per band.

### PUMP IT UP

| Work | Cycles |
| --- | --- |
| Rotating rays: copy one of 4 pre-built frames outside the boombox (about 500 bytes) | 5,500 |
| Boombox body: static, copied in about 270 bytes | 3,000 |
| Speaker cones: 4 sizes, 2 × 48 bytes | 1,500 |
| Zooming word: 6 zoom steps × 3 words, masked, up to about 360 bytes at the largest | up to 25,000 |
| LCD (+ invert on "UP!") | 12,000–15,600 |
| **Total** | **about 47,000–50,000 at worst (70–75%)** |

This is the heaviest scene, and only in the first frame of each beat, when the word is biggest. With 8-fold symmetry, a 22.5° turn of the rays repeats, so 4 frames cover it.

### B-boy break

| Work | Cycles |
| --- | --- |
| Erase the dancer: clear about 220 bytes | 3,500 |
| Dancer: one of 12 windmill poses plus the freeze, about 220 bytes, opaque on white | 3,300 |
| Keyboard: patch the pressed keys (about 4 keys × 14 bytes) | 1,000 |
| Title wobble: redraw 2 bands | 2,500 |
| LCD | 12,000 |
| **Total** | **about 22,000 (33%)** |

The windmill angle advances 0.55 rad a frame, so about 12 poses complete a turn. Horizontal drift is free, since only the column changes.

### Scratch

| Work | Cycles |
| --- | --- |
| Platter base: copy grooves and plinth, about 390 bytes | 4,500 |
| Label: XOR one of 16 rotation frames, 54 bytes | 2,700 |
| Glints: 2–3 radial lines, about 16 pixels each, XOR | 4,000 |
| Hand on scratch bars: one of 8 arc positions, masked, about 125 bytes | 9,000 |
| Cut word (WIKKA/WUB/ZIKK): 3 zooms, masked, about 120 bytes | 8,500 |
| Fader, tone arm | 1,000 |
| LCD | 12,000 |
| **Total** | **about 42,000 (62%)** |

Back-and-forth scratching is just the angle changing direction, which is free. The label and glints follow the angle from a 256-step table.

### Inverted keyboard

| Work | Cycles |
| --- | --- |
| Clear the work area | 4,000 |
| Dancer upside down: the same poses through a 256-byte bit-reverse table | 11,000 |
| Sine scroller: 96 columns, 13-pixel font columns shifted to their row (reuses the skull's y-shear approach) | 19,000 |
| Keyboard at the top: patch the pressed keys | 1,000 |
| LCD with whole-screen invert on alternate bars | 15,600 |
| **Total** | **about 51,000 (75%)** |

## Verdict on speed

Every scene fits the 75 ms frame, with the worst (invert and pump) at about 75%. The model's timing should hold on the hardware, with no slowdown on the beat.

## ROM

There's about 32 KB of external ROM: `$0000–$17FF` as data, `$1800–$3FFF`, and `$8000–$BFFF`, apart from the firmware that must be kept.

| Data | Bytes |
| --- | --- |
| Piece: sketch events + 8 stage images | 5,000 |
| Tagger body and arm poses + masks, brick pattern | 900 |
| Pump: 4 ray frames | 3,000 |
| Pump: boombox, cones, 3 words × 6 zooms | 4,300 |
| B-boy: 13 poses (the inverted copy comes from the bit-reverse table) | 3,200 |
| Keyboard, bit-reverse table | 450 |
| Scroller text, pre-rendered as 2-byte columns | 1,200 |
| Scratch: platter, 16 label frames, 8 hand poses, 3 words × 3 zooms | 4,700 |
| Small texts (YO!, 1985, B-BOY BREAK, SPIN) | 500 |
| **Data total** | **about 23,000** |
| Code (estimate, the skull demo's engine was 6 KB) | 5,000 |
| **Total** | **about 28,000 of about 32,000** |

That's tight but fits.
- **The biggest saving if needed:** the pump rays could be drawn at run time from a column table instead of stored frames (−3 KB, +about 6,000 cycles).
- **The biggest risk:** sprites whose vertical position isn't byte-aligned, which need either pre-shifted copies (more ROM) or run-time shifting (about 60 cycles a column).

## Order to build

1. **The frame loop:** beat engine, buffer, LCD send with horizontal shake and invert. This checks the 12,000-cycle send and the budget.
2. **The break scene:** the simplest, as the sprite and keyboard path.
3. **Pump:** the worst case for masked blits.
4. **Tag:** event lists and stage images.
5. **Scratch.**
6. **Invert:** the scroller and bit-reverse.

Benchmark each scene against these numbers as it lands.

## Frame pacing (done)

There is no timer, so every frame is padded to 68,250 cycles (75 ms at 910 kHz) with a delay loop.
`python3 nframe.py pace` runs the whole show in the emulator twice (no padding, then one pad unit
everywhere), reads each frame's cost from `fxbench`'s `BENCH_M` marks, and writes `demo/pace.bin`:
one byte per frame, in pad units of about 190 cycles. Paced frames measure 68,156-68,344 cycles
(74.9-75.1 ms). The table costs 876 bytes of ROM; 388 bytes are left.
Re-run `pace` whenever any scene's code or data changes.
