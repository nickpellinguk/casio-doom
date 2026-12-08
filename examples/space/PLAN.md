# A wireframe space-flight engine for the NM-320: plan

## The question

Can the core of an early-1980s 3D space-flight game run on the fx-8000G's NM-320?
The game in question had ships in hidden-line wireframe, a bubble of objects moving
around the player, and pitch and roll, all running on a 2 MHz 6502. The NM-320 is
also 8-bit, but very different: nibble-oriented flags, no multiply, a 96×64 LCD
driven a nibble at a time, and 2 KB of RAM on the fx-7000G.

The engine here is original code, data and design. It uses the standard techniques
of the period. Mark Moxon's annotated Elite source
(github.com/markmoxon/elite-source-code-library) was read to learn which techniques
made a game of that kind fit a 6502. No routines, tables or data are translated from
it. Where a technique below was learned from his commentary, that is noted, with
credit to him.

## Techniques we will use

| Technique | What it does | Source of the idea |
|---|---|---|
| Sign-magnitude fixed point | 8-bit magnitudes plus a sign bit. Multiplies work on magnitudes, and the sign is an XOR. | Moxon's notes on MULT1/MLS; common 8-bit practice |
| Multiply/divide by log tables | log(a)+log(b), then antilog. One table pair replaces a shift-and-add loop. | Moxon's notes on FMLTU/LL28 ("multiplication and division using logarithms") |
| Orientation as three unit vectors | Each ship carries its nose, roof and side vectors. Coordinates are 16-bit, with ±1 scaled to a power of two. | Moxon, "Orientation vectors" |
| Small-angle rotation | X' = X(1−ε) + Y·a, Y' = Y(1−ε) − X'·a. Using the *new* X (the Minsky circle trick) keeps the rotation stable. | Moxon's notes on MVS4/MVS5 |
| Periodic tidying | Re-orthonormalise one ship's vectors every few frames, spread across the frame counter. | Moxon's notes on TIDY and MVEIT part 1 |
| Moving the universe, not the player | Each frame every object is rotated by the player's pitch/roll and moved by the player's speed. The player stays at the origin. | Moxon, MVEIT parts 5–7 |
| Back-face culling | The dot product of each face normal with the view vector to the ship gives visible faces. An edge is drawn if either of its two faces is visible. | Moxon, LL9 parts 5–7 |
| Distance culling and level of detail | Skip faces, or draw a dot, when a ship is far away. | Moxon, LL9 part 2 |
| Line heap and erase-by-redraw | Store each ship's drawn lines, then XOR them again to erase before redrawing. This avoids clearing the whole screen. | Moxon, "the ship line heap" |
| Clipping | Outcodes on 16-bit end points, then a clip to the screen box with one divide per clipped end. | Moxon, LL145; standard Cohen–Sutherland |
| Line drawing | Bresenham with the step axis chosen by slope. We already have NM-320 line code. | Ours (corridor, glass) |

## The NM-320 side

| Area | Plan |
|---|---|
| Screen | 96×64 graph screen. We draw into a 768-byte RAM frame buffer in our own band layout, then copy it to the LCD each frame. The LCD copy costs about 3 k cycles, which we have measured before. |
| Erasing | Two options: XOR redraw, as the line heap above does, or clearing the 768-byte buffer each frame (a BUP block fill is cheap). Measure both: the buffer may make clear-and-redraw faster than keeping a heap. |
| Multiply | 8×8 → 16 by a quarter-square table: (a+b)²/4 − (a−b)²/4. This takes 2 table reads and a 16-bit subtract, about 60 cycles. The table is 1 KB in external ROM. Compare it with log tables, which are smaller but less accurate. |
| Divide | Only perspective needs one: x·k/z. A reciprocal table on z with a multiply gives about 2 multiplies per vertex. |
| RAM (2 KB) | Frame buffer 768 B. Bubble of 6 objects × ~24 B (position 3×3 B, orientation 9×1 B, speed, pitch/roll, type) ≈ 150 B. Projected-vertex scratch ~64 B. Stack and variables in the rest. Ship models, code and tables all live in external ROM. |
| Ships | Original designs, each 8–16 vertices, 6–10 faces and 12–24 edges, made in Python and stored as packed tables. |

## Cost per frame, an estimate

For one ship of 12 vertices and 8 faces:

| Step | Multiplies |
|---|---|
| Move the ship by the player's pitch, roll and speed | about 6 |
| Rotate its orientation by its own pitch and roll | about 12 |
| Cull its faces (normal · view vector) | 8 × 3 = 24 |
| Transform its vertices to view space | 12 × 9 = 108 |
| Perspective divide | 12 × 2 = 24 |
| **Total** | **about 175 multiplies** |

At about 60 cycles per multiply, plus overhead, that is about 15 k cycles. Lines add
about 20 edges × ~25 px × ~25 cycles ≈ 12 k cycles. Our demos run about 40 k
cycles in a 20 fps frame, so **one ship at 15–20 fps and three ships at 6–10 fps**
look reachable. The prototype will check that.

Two ways to save multiplies, both worth testing:

- Only transform the vertices of visible faces.
- Store vertices as small integers with a shared scale.

## Milestones

| | Milestone | What it shows |
|---|---|---|
| 1 | **Maths kernel** | Signed 8×8 multiply, 16-bit dot product, reciprocal. Tested on the emulator against Python with random inputs, with cycle counts. |
| 2 | **One tumbling ship** | Fixed position, rotating orientation, hidden-line wireframe into the RAM buffer, copied to the LCD. Measure fps. Output: a GIF. |
| 3 | **Flight** | The ship flies past and turns, the player pitches and rolls with the cursor keys, and a star field streams by. Tidying runs on a frame counter. |
| 4 | **The bubble** | Up to 3–6 ships, with distance culling and a dot for far ships. A table of fps against ship count answers the original question. |
| 5 | **Optional** | Crosshair laser and hit test, simple steering AI, a 1-line text status (speed, a contact count) on the bottom row. |

Each milestone ends with a GIF from the emulator and a cycles-per-frame figure, set
beside typical figures for the 6502 (a 2 MHz BBC Micro has about 40 k cycles per
50 Hz frame, so roughly 100–200 k cycles per game frame at 10–20 fps).

## Files

All code goes in `examples/space/`, built with our existing `tools/asm.py` and
`tools/extrom.py`:

| File | Contents |
|---|---|
| `model.py` | Python reference engine. It uses the same fixed point as the NM-320 code, so frames can be compared byte for byte. |
| `ships.py` | Original ship designs and the table packer. |
| `engine.py` | The NM-320 code generator. |
| `README.md` | Results and credits. |
