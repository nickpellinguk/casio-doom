# casio-doom

Can a 1985 Casio graphing calculator run Doom? No. Can it draw something that
feels like Doom? Yes.

![A curved panelled corridor with a checkerboard floor, drawn on the calculator](media/corridor.png)

`examples/corridor/` is the Doom-like view this repo was named for, done
mathematically: the inside of a ring between two cylinders, bending right,
with Doom-ish tech wall panels, a checkerboard floor and circular lines on
the ceiling. Each column needs one ray-circle intersection, drawn as a few
Lines (dark bands top and bottom, two dark insets in a light frame), then
each floor or ceiling pixel is one point on a plane. It's 412 bytes in one
program and takes about **14 minutes**.

```bash
./build/fxrun examples/corridor/run.txt
```

`corridor.py` is the Python reference renderer and `model.py` mirrors the
calculator program. `walk.py` renders a looping GIF of walking round the
ring (`corridor-walk.gif`).

This repository has:

- **`examples/corridor/`**, the curved corridor above.
- **`examples/portal/`**, a ray-traced chamber with linked portals (see below).
- **`examples/glass/`**, a ray-traced refracting glass ball (see below).
- **`examples/blocks/`**, a valley of blocks drawn by grid ray traversal (see below).
- **`examples/city/`**, a top-down procedural city of leaning buildings (see below).
- **`examples/teapot/`**, the Utah teapot, ray marched on the FX-8000G (see below).
- **`examples/bounce/`**, a bouncing checkered ball in machine code (see below).
- **`examples/luge/`**, a first-person run down the Cortina 2026 Olympic luge track, live (see below).
- **`examples/solids/`**, checkered solids rendered in real time (see below).
- **`examples/doom.fx`**, the original Doom mock-up: a 367-byte listing you can type into a
  real fx-7000G or FX-8000G.
- **`fxrun`**, a command-line, scriptable build of Piotr Piatek's
  [Casio FX-8000G emulator](https://pisi.com.pl/piotr433/fx8000ee.htm). It
  needs no window, Wine or virtual display. It runs the real ROM in emulated
  time, much faster than real time, and saves screenshots or animation frames.
- **`web/`**, the same emulator compiled to WebAssembly: a web page (`docs/emulator/`,
  for GitHub Pages) that loads a directory of ROM images from GitHub named in its address,
  e.g. `emulator/?rom=owner/repo/out/rom-bounce`, so the demos can be played in a browser
  (see [`web/README.md`](web/README.md)).
- **`examples/doom-prog.txt`**, a key script that types the program into
  Prog 0 in WRT mode, checks the memory used, and runs it.
- **`examples/doom.txt`**, the earlier version: the same scene typed as
  direct commands at the RUN prompt, without storing a program.
  ![Fake Doom typed as direct commands](media/doom-fast.gif)
- **`examples/pong.fx`**, a playable, turn-based Pong (see below), and
  **`examples/pong-play.txt`**, which types it in and plays a demo game.
- **`examples/mandel.fx`**, the world's slowest Mandelbrot generator (see
  below), and **`examples/mandel-run.txt`**, which runs it.
- **`examples/frak/`**, a mock-up of the Frak! level 1 front screen (see
  below).
- **`examples/bits/`**, a renderer that draws numbers as columns of binary
  dots, used to draw the real Trogg and Scrubbly sprites (see below).
- **`examples/frak7000/`**, the Frak! screen again, redone with the renderer
  and squeezed into the fx-7000G's memory (see below).
- **`examples/linux/`**, "Linux" for the fx-7000G: a Tux splash, a boot log
  and a login that says PERMISSION DENIED to everyone (see below).
- **`tools/`**, a machine-code experiment: the corridor redrawn in the
  calculator's own CPU instructions instead of the built-in language, about
  57,000 times faster (see below).

## A machine-code corridor

![The corridor walk, drawn by native machine code](media/corridor-native-walk.gif)

The corridor above is drawn by the built-in programming language and takes
about 14 minutes a frame. `tools/` redraws it in the calculator's **own
machine code** instead, and the same frame takes about **14 ms** — roughly
**57,000 times faster**. The walk loop above runs on the emulated fx-7000G
with no interpreter involved.

The fx-7000G's CPU is a NEC µPD1007 (an "NM-320" core): an 8-bit,
nibble-oriented calculator chip (byte registers and arithmetic, with
nibble flags, nibble shifts and a nibble-wide LCD interface) with no
multiply, no divide and no trig in its instruction set. Its program ROM is **masked into the processor** and
can't be changed on real hardware — but the separate external ROM *can* be
(it's an ordinary chip), and the CPU executes code from it. So this is a
pure **external-ROM** modification: the internal ROM is never touched.

How it works, all driven from Python:

- **`tools/nm320.py`** — opcode tables parsed straight out of the emulator's
  `decode.pas`, plus a disassembler for the internal ROM (fixed 3-byte words)
  and the external ROM (byte-packed, variable length). Used to reverse the
  boot flow and find a hook point in the idle loop.
- **`tools/asm.py`** — a small NM-320 assembler. Every operand encoding is
  self-checked against the emulator's own register/address decoders, so a
  wrong byte is caught in Python rather than on the (emulated) silicon.
- **`tools/precompute.py`** — because the corridor's geometry is constant as
  the camera walks the ring (every `sqrt`/`atan`/`hypot` is
  rotation-independent), the ray-casting is done once, in Python, and baked
  into the HD44352 LCD byte layout. The calculator does no geometry at all.
- **`tools/raycaster.py`** — injects a stub that streams one precomputed frame
  to the LCD (`LDM` from ROM into registers, `STLEM` from registers to the
  display controller) and hooks the idle loop so it runs. Pixel-identical to
  the reference renderer.
- **`tools/animate.py`** — the walk loop. The ceiling never changes as you
  walk, so band 0 is blitted once and only the dynamic 672-byte region is
  streamed per frame, fitting 18 frames in the external ROM's spare space.
- **`tools/fxtrace.pas`** — a PC-histogram / cycle-timing build of the
  emulator, used to locate the idle-loop hook and measure the speed-up.

```bash
./build.sh                                   # build the emulator (needs the ROMs)
python3 tools/raycaster.py                   # one static frame
./build/fxrun -d out/rom-raycaster -         # run the patched ROM
python3 tools/animate.py                     # the walking loop
```

This only runs on the emulator: on a real fx-7000G there's no way to load
native code without physically replacing the external ROM chip.

## A walkable Doom-style map

![Walking through the map with the arrow keys, at the calculator's real speed](media/doom-walk.gif)

`doom/` is a native (external-ROM) renderer for a small grid map: textured walls, a chequered
floor, ceiling lights, a Doom-style status panel (ammo, health, a face, armour) and an original
hand and pistol, drawn at about 4 frames a second on the emulated fx-7000G. The view is 7 bands
(56 rows) over the panel. The walls come
from a span caster (`doom/nspan.py`): a ray cast in the log domain at the ends of each span of
columns, then the columns between filled from the face they share, without casting each one.
Each wall panel is a recess, with its shadowed inner side drawn from pre-built columns. The floor
is built from shared sprite pieces per view direction (`doom/nfloor8.py`). Most of the speed comes from
the CPU's 8-register run instructions: 8 columns are rendered at a time into registers and
transposed into bands, spans are filled with block copies (`BUP`), the light sprites and the gun
are masked in with 8-byte AND/OR runs, and the one multiply uses a quarter-square table. `doom/ngame.py` puts
them together into the game. The GIF above is recorded at the calculator's real speed: one GIF
frame per game frame, captured as the frame starts and shown for as long as it took to draw.

[**Play it in the browser**](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-doom&title=Doom-style%20map)
(the emulator's keys: arrow keys to turn and walk, 7 and 9 to walk forward turning).

Controls: **LEFT** and **RIGHT** turn 22.5 degrees a frame while held (a quick tap is one step), **UP** and **DOWN** walk forward
and back while held, and **7** and **9** walk forward turning left or right (22.5 degrees a
frame) while held, for rounding corners. You slide along walls rather than stopping dead.
The GIF's route is planned by `doom/tour.py`, which simulates the game's own movement and
collision, and is played back one key byte a frame through the game's key handling.

```bash
python3 doom/walk.py          # build the game ROM, play the planned route, write media/doom-walk.gif
python3 doom/ngame.py         # single frames: walls and floor checked exactly against their Python models
```

## A level of ramps and drops

![Walking the ramps level's loop, about the calculator's real speed](examples/stellar/zoneplay-walk.gif)

`examples/stellar/zoneplay.py` is a small 3D level you can walk round on the calculator. It has a tall
atrium under a balcony, a ramp down into a sunken hall, a long ramp up to a gallery over the hall, a
twisting passage out onto a high ledge, a drop into a cavern, and a ramp back up to the balcony. The
renderer (`examples/stellar/zonewalknative.py`) draws the level's rectangular zones as solid faces with
dotted creases where floors and ceilings step. It walks from the camera's zone through the openings it can
see, culling sides that face away.

It is an **FX-8000G** demo: it needs that model's 8 KB of RAM (it uses about 5.4 KB: the toggle bitmap, the
portal windows' per-column bounds, vertex records and height caches, the grid-corner tables and the edge
buffer). The fx-7000G is assumed throughout this repo to have 2 KB (`BENCH_RAM2K=1`), so the ROM won't run
there. The emulator is Piotr Piatek's FX-8000G emulator, which models the 8 KB directly.

[**Play it in the browser**](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-zoneplay&title=Ramps%20and%20drops)
(the emulator's keys: arrow keys to turn and walk, 7 and 9 to walk forward turning).

Controls: **LEFT** and **RIGHT** turn 11.25 degrees a frame while held, **UP** and **DOWN** walk forward and back,
and **7** and **9** walk forward turning left or right. You slide along walls, walk up the ramps, and drop off
ledges, but can't climb back up a drop. To get back up, follow the loop round.

## Racing game models (parked)

![Road racer model](racer/racer-model.gif) ![Pipe racer model](racer/pipe-model.gif) ![Ring-world tube model](racer/ringtube-model.gif)

`racer/` holds three Python models for a racing demo, parked before any native code. They were
designed around the same tricks as Doom: everything pre-built for fixed screen positions, then
drawn with 8-column runs.

- **`model.py` and `sim.py`**, a pseudo-3D road racer: one centre and slope per 8-row band,
  grass, kerbs and dashes from per-row phases, rival cars pre-scaled per depth slot, and the game
  logic (curves, steering, overtaking, laps).
- **`pipe.py`**, a pipe racer: per bend shape, each pixel's depth and angle are pre-built, and a
  frame is a depth stripe XOR an angle stripe, so the rings rush at you and the pipe spins.
- **`ringtube.py`**, the 3D Wars ring-world trench closed into a full tube of tech panels that
  climbs away ahead, with a 4-frame forward loop and roll.

## Pong

![A demo game of Pong: three points, then a miss](media/pong.gif)

The calculator can't read a key while a program is running, so real-time
Pong is impossible. This version is turn-based and suits the hardware:

1. The computer serves from the right at a random height and angle. The ball
   bounces off the top and bottom walls and leaves a trail.
2. At the halfway line the game stops with a flashing pointer on your side.
   Move it up or down with the arrow keys to where you think the ball will
   arrive, then press `EXE`. The ruler on the left edge has a tick every 10
   pixels.
3. The ball finishes its path. If your paddle is within 5 pixels, you score
   and the next serve starts. A miss ends the game and shows your score.

It's 264 bytes on the emulator, so it should fit on an fx-7000G. Type it into
any program area the same way as DOOM (below); the demo script uses Prog 1.

Two tricks make it work in so little memory:

- **Input:** `Plot x,y◢` stops with a pointer you can move, and `Plot` leaves
  the pointer's position in X and Y. So the paddle is just `Y→H`.
- **Bouncing without branches:** the ball's height is kept "unfolded", as if
  there were no walls, and `61-Abs (60-120Frac (V÷120))` folds it back between
  the walls each step.

The demo game scores 3: it plays the first three serves (one of them 2
pixels off, still inside the paddle) and misses the fourth on purpose. The
emulator is deterministic, so `Ran#` gives the same serves on every run.

The flashes of "done" on the text screen, and the brief gaps in the trail
after each pause, are the calculator's own behaviour: `◢` prints "done", and
the graph screen is redrawn after it.

## The world's slowest Mandelbrot generator

![The Mandelbrot set appearing over 33 minutes of calculator time](media/mandelbrot.gif)

`examples/mandel.fx` (164 bytes) tests every pixel by iterating z → z² + c up
to 15 times. The set is symmetric, so it only calculates the top half and
plots each point twice. Even so, it takes **32 minutes 56 seconds** of
calculator time. The emulator does it in about 7 seconds.

`examples/mandel-run.txt` types it into Prog 2, runs it and records a frame
every 2 seconds of calculator time. The time-lapse above uses the frames that
caught the graph screen.

While it runs, a real calculator mostly shows its text screen: it switches to
text whenever a statement that isn't a graph command runs, and only shows
the graph again after a graph command. So the program plots a dot on the
bottom axis after each column to flash the picture up, and ends with
`Graph Y=0` (which redraws only the bottom axis) so it finishes on the
picture. Then the calculator's auto power-off turns the display off 6
minutes later.

The FX-8000G is the fx-7000G's sibling: same 96×64 screen, keyboard and
programming language, but with more program memory. Anything drawn here works
the same way on an fx-7000G, as long as it fits in that model's 422 steps.

## A Boing ball, live

![A checkered Boing ball spinning and tumbling, recorded from the emulator](examples/boing/boing-native.gif)

`examples/boing/` draws a checkered Amiga-style Boing ball live, in machine code from the external ROM. The ball
spins about its axis while the axis tumbles and wobbles, and every frame is worked out from scratch: only the
axis's path (9 bytes a frame) is a table. It runs at about 3.7 frames a second on the emulator.

- **Squares from circles.** A square's colour is the parity of which side of 11 circles the point is on: 7
  parallels and 4 meridians. So the picture is just the visible parts of 11 circles, drawn as row toggles
  and filled by a running XOR along each row as the bytes stream to the LCD (the free-zone renderer's fill).
- **Points by table.** Each circle is 24 points, 12 for the small ones near the poles. A point is a sum of
  the axis vectors times fixed sines (15° steps), so every multiply is a lookup in a 256-byte table.
- **The limb.** A segment that goes behind the ball is cut where it crosses the edge, and the cut's angle
  round the edge is noted. The edge arcs that close each region are then XORed together in one walk round
  the edge, from precomputed toggle lists.
- **Exact.** `imodel.py` is an integer model with the same tables and arithmetic. The emulator's screen
  matches it pixel for pixel, frame by frame.

[**Watch it in the browser**](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-boing&title=Boing)

```bash
python3 examples/boing/boingnative.py test       # frames' toggle bitmaps against the model (RAM dumps)
```

```bash
python3 examples/boing/boingnative.py rec 30000  # build out/rom-boing, record it, check every shown frame
```

### Bouncing, with the floor turning

![A smaller Boing ball bouncing round the screen, each wall becoming the floor in turn](examples/boing/boing-bounce.gif)

The same renderer with a 20-pixel ball, moved each frame by a column and row offset (the toggles, the
limb lists and the ring list all take it), and a wilder tumble: the axis sweeps round twice a loop and nods
from 10° to 100°, so the poles roll into view. Gravity points at the floor. The ball travels along the bottom
to the right, bouncing; when it reaches the wall ahead, at whatever height, that wall becomes the floor and
its velocity resets: it rebounds straight off the new floor and falls all the way back to it before
bouncing on, up the right edge, along the top to the left, then down the left edge. Each leg's speed is chosen
so the ball meets the wall ahead at the same point of a bounce, so the loop closes. The fill only works on the
8-column chunks the ball covers, and clears them as it goes. About 4.1 frames a second.

[**Watch it in the browser**](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-boing-bounce&title=Boing%20bounce)

```bash
python3 examples/boing/bounce.py rec 30000       # build out/rom-boing-bounce, record it, check every shown frame
```

## The Cortina luge run

![A first-person run down an ice channel, banking through the curves, with each curve's number on the top line](examples/luge/luge.gif)

`examples/luge/` rides the luge track of the Milano Cortina 2026 Winter Olympics (the Cortina Sliding Centre)
from start to finish, drawn live in machine code from the external ROM: 289 frames, about 70 seconds at a
steady 4.1 frames a second. As you reach each curve, its number shows on the top line.

- **The track is a stylised reconstruction.** What's real: 16 curves, the men's 1,478 m run, curve 4
  ("Labirinti") as three fast curves back to back, and the track steepening from curve 9. The curves' exact
  angles and radii aren't published, so those are invented, and the run is compressed to fit the ROM.
  Labirinti is the only curve name shown; it's the only one confirmed in public sources.
- **The renderer is the trench's.** The ice channel is a string of U-shaped rings ahead of the camera, each
  placed by one small transform worked out on the calculator. Their panels are edge flags, filled by a running
  XOR as the bytes go to the LCD.
- **The sled banks, not the channel.** In a curve the sled rides up the outside wall, so the whole view rolls
  as one. The roll is stored once a frame, and a frame's data is 25 bytes.
- **Exact.** The emulator's screen matches the Python model pixel for pixel.

[**Watch it in the browser**](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-luge&title=Luge)

```bash
python3 examples/luge/player.py      # build out/rom-luge, check frames against the model
```

## A rotating globe

![A rotating globe](examples/globe/globe.gif)

[**Watch it in the browser**](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-globe&title=Globe)

Continents in black, country borders in white, a dotted latitude and longitude grid on the sea, turning west to east at about 6.7 frames a second, rendered live
(`examples/globe/globenative.py`). With the axis upright every screen row is one latitude, so each row has its
own 256-byte map page: the land along that latitude in 128 longitude cells, written twice so the index wraps for
free, and stored already masked with that row's bit in the LCD byte. Each pixel keeps one fixed number, the cell
it shows at rest. The spin sits in I0's low byte and the row's page in its high byte, so a pixel is a single
18-cycle `ld_ro`. Eight rows of eight pixels are ORed into eight LCD bytes, masked to the disc, given the limb
ring, and sent straight to the LCD. Every recorded frame matches the Python model bit for bit. Map data: Natural
Earth 1:110m countries (public domain), reduced to `globe-cells.bin`.

```
python3 examples/globe/globenative.py rec 25000     # build out/rom-globe, record, check every frame, globe.gif
GLOBE_GEOJSON=countries.geojson python3 examples/globe/globenative.py rom   # remake the cells from Natural Earth
```

## Frak! (playable)

![Frak! on the calculator](frak/frak_a1.gif)

Frak! at quarter scale, as a native game from the external ROM: a menu of nine levels, the Trogg,
his yoyo, ladders, meanies and hazards. `python3 frak/frakrom.py` builds `out/rom-frak`. It reads the levels from a
[steamfrak-8bit](https://github.com/nickpellinguk/steamfrak-8bit) checkout, which it expects at
`../nickpellinguk/steamfrak-8bit`; set `FRAK8` to use another path.

[**Play it in the browser**](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-frak&title=Frak!)

| Calculator | Browser | |
|---|---|---|
| ↑ ↓, EXE | ↑ ↓, Enter | menu: choose a level, start it |
| ← → | ← → | walk |
| ↑ ↓ | ↑ ↓ | climb ladders |
| SHIFT | Shift | jump the way he faces |
| EXE | Enter | throw the yoyo (hold it for longer) |
| AC | Esc | back to the menu |

## Frak! front screen

![The Frak! level 1 front screen drawn on the calculator](media/frak.gif)

A mock-up (not playable) of the first screen of Frak! level 1: the Trogg in
outline at the bottom left, three Scrubblies, the ledges with their rock
baskets, and the ladders. Positions come from `room_A_1` in
[steamfrak](https://github.com/nickpellinguk/steamfrak), scaled down about
3 times; the sprites are hand-drawn outlines based on the BBC Micro ones.

It's four programs in `examples/frak/`:

| Program | File | Draws |
|---|---|---|
| Prog 0 | `screen.fx` | the screen, calling the others |
| Prog 1 | `ledge.fx` | a run of ledge segments (A, B = left end and top, N = segments) |
| Prog 2 | `ladder.fx` | a ladder (A, B = centre and top, L = length) |
| Prog 3 | `scrubbly.fx` | a Scrubbly (A, B = feet) |

```bash
./build/fxrun examples/frak/run.txt
```

It draws in about 23 seconds of calculator time and uses 1178 bytes, so it
needs the FX-8000G's memory: it won't fit in an fx-7000G's 422 steps.

`examples/frak/generate.py` rebuilds the listings from the room data. It
expects a steamfrak checkout next to this repository, or its path as an
argument.

Approximations: the view is the left 290 pixels of the room. The ladder behind
the Trogg stops above his head, because overlapping outlines merge into a
blob at this size, and gems and keys are left out.

## Frak! front screen, compact version

![The compact Frak! screen building up](media/frak7000.gif)

The same screen, aimed at the fx-7000G's 422 steps and looking more like the
game. Everything is drawn by the binary column renderer as pixel art:

- **Sprites:** a 9×9 Scrubbly and a 9×9 Trogg, three 9-row columns per
  number. They're 9 rows tall like the ladder segment, so they reuse its
  width and height settings, and the Trogg fits in three numbers. The
  Scrubbly is left-right symmetric, so only its left half and centre column
  are stored (two numbers), and the renderer mirrors them:
  it also plots each dot at column E−A, where E is twice the mirror axis. For
  everything else E is 0 or negative, so the mirror image lands off-screen,
  which the calculator silently ignores.
- **Ledges:** one 5×4 segment (a strip with a rock basket), number 219475,
  repeated to the right.
- **Ladders:** one 3×9 segment, a pole with three rungs (number
  19398217), like the BBC ladder sprite. Each ladder is one segment, or two
  for the long one, overlapping the ledges where it needs to. (A 5-wide
  segment three rungs tall would be 45 binary digits, too many for one
  number.)

It's five programs in `examples/frak7000/`, plus a little setup, all made by
`generate.py`:

| Program | File | Bytes | Does |
|---|---|---|---|
| Prog 0 | `screen.fx` | 250 | places everything |
| Prog 1 | `repeat.fx` | 40 | draws a bitmap N times in a row or column |
| Prog 2 | `pair.fx` | 16 | draws Prog 1 twice, S columns apart |
| Prog 3 | `scrubbly.fx` | 22 | a Scrubbly: two numbers, mirrored, placed by its mirror axis |
| Prog 4 | `render.fx` | 75 | the renderer, with mirroring |

**Setup, by hand in RUN mode, before running Prog 0:**

1. Set the Range to `1, 95, 0, 1, 63, 0` on the Range screen. That also
   clears the graph.
2. Store the sprite and segment numbers in letters (`setup.fx`):

   ```
   219475→I
   19398217→L
   126371864→T
   52308745→R
   656699→G
   90786392→M
   34266→Z
   ```

The 26 letter variables are separate from program memory, so these cost no
program steps, and the programs use one letter for each number instead of up
to 9 digits. Both settings survive between runs; running Prog 0 again just
redraws the same picture over itself.

```bash
./build/fxrun examples/frak7000/run.txt
```

**Size:** 397 bytes on the calculator, which **fits the fx-7000G's 422 steps**
with 25 to spare. (`bytes.py` gives the per-file counts; its total is a few
bytes higher.) It started at 1178 for the outline version; moving the setup
out of Prog 0 took it from 455 to 397. It draws in about a minute and a half
of calculator time. It's only been run on the emulated FX-8000G, not on a
real fx-7000G.

Two limits shaped it:

- **10 typed digits:** the calculator works with about 13 digits (halving is
  exact up to 39 binary digits), but only 10 can be typed into a number. So
  each number holds at most 33 binary digits: three 11-row columns.
- **Byte cost:** every digit and command costs a byte, so values shared by
  several objects (a row, a length) are set once. The five blocks of the
  staircase step evenly (20 room pixels right and 7 down), so Prog 1 draws
  them in one call, with its steps E and F set to the staircase's slope.
  The middle-left platform is 6 blocks wide like the top two (it's 5 in
  the original), so all three share one length.
- **Top to bottom:** this renderer draws each column from the top row down
  (lowest binary digit at the top), which made the 11-row Trogg's numbers
  4 digits shorter, because his empty space was at the top right.
- **Pairs:** many objects come in pairs 42 columns apart (the platforms,
  ladders and bottom ledges on the left and right halves of the screen), so
  Prog 2 draws one at A and another at A+S, with S=42. A few objects moved
  a pixel to line up, and the long ladder became two single segments so its
  top half pairs with the left ladder. The lower right-hand ladders are a
  pair 25 apart, so they're drawn last with S=25. (A fixed +25 Prog 2 for
  the right-hand pairs alone was 11 bytes worse.)
- **Placing by E:** a Scrubbly is placed by its mirror axis E rather than
  its left column. The renderer moves A on, but leaves E alone, so the two
  Scrubblies in the same column only need a new top row.
- **Simplified:** the 2-block platform at the bottom right is a single
  ledge, under the short ladder. It has no partner 42 columns away, so it
  costs its own call (8 bytes).
- **Magic numbers last:** no number has a shorter form (powers, squares,
  EXP notation): they're effectively random bit patterns. The final pass
  found other small savings instead:
  - `Range` clears the graph screen, so `Cls` isn't needed.
  - The Scrubbly's second number held column 5, which the mirror draws
    anyway; with it zeroed the number is 5 digits, not 9.
  - Staircase steps of 1 and −2 instead of 1.4 and −2.1.
  - The bottom ledges are 3 rows higher, so the Trogg's top row is 17, where
    the ladders leave C. The lower ladders now reach their ledges, and the
    ladder above the Trogg comes down to his head, as in the original.
  - Tried and rejected: `Mcl` doesn't clear variables inside a program;
    `Range` with five values draws an axis; a condition needs a comparison
    (`Frac D⇒` is a syntax error).

## Linux on the fx-7000G

![A fake Linux boot: Tux splash, boot log, and a login that refuses everyone](media/linux.gif)

A friend's challenge: run Linux on the fx-7000G. `examples/linux/` fakes it in
349 bytes, well inside the 422 steps:

1. **Splash:** a 13×16 Tux, drawn by the binary column renderer. He's
   symmetric, so only half of him is stored, as four numbers. He stays up
   for about 4½ seconds: four `Graph Y=0` commands, which draw nothing
   (y=0 is off-screen) but take about 1.1 s each and keep the graph screen
   showing. A counting loop would switch to the text screen.
2. **Boot log:** kernel-style timestamps, the real CPU (NEC μPD1007 at
   910 kHz) and the memory (422 steps). All capitals, because that's all you
   can type into a string, like an early Unix terminal; 16 characters a line.
   It stays up for about 3 seconds (a count-down loop), then an empty line.
3. **Login:** `FX7000G LOGIN`, then `?`. It only takes numbers, and refuses
   every one with `PERMISSION DENIED` (on two lines: the phrase is 17
   characters, one more than a line holds), forever.

```bash
./build/fxrun examples/linux/run.txt
```

| Program | File | Bytes |
|---|---|---|
| Prog 0 | `linux.fx` | 274 |
| Prog 1 | `render.fx` | 75 |

`generate.py` makes `linux.fx` from the Tux pixel art.

## A day-long ray tracer

![A mirror sphere on a chequered floor, ray traced on the calculator](media/raytrace.png)

`examples/raytrace/` ray traces a mirror sphere on a chequered floor, with a
shadow, one reflection bounce, N jittered rays per pixel and ordered
dithering. It's 420 bytes (Prog 0 loops over pixels, Prog 1 traces a ray).
Set the Range to `1, 95, 0, 1, 63, 0` and N before running. With N=1 it takes
about 45 minutes of calculator time; with N=32, about **20 hours**.

```bash
./build/fxrun examples/raytrace/run.txt
```

## A day-and-a-half chess pawn

![A checkered chess pawn, ray marched on the calculator](media/pawn.png)

`examples/pawn/` ray marches a chess pawn built from cylinders, cones, a disk
and a sphere (from a 2004 VideoCore renderer), with a cylindrical
checkerboard of 12 sectors and an outline found by re-tracing each missed
pixel's neighbours. Prog 1 traces one ray, Prog 0 loops over pixels: 421
bytes, with constants preset in `setup.fx`. It takes about **36 hours** of
calculator time.

```bash
./build/fxrun examples/pawn/run.txt
```

`pawn.py` is the Python reference renderer used to choose the framing, and
`model.py` mirrors the calculator algorithm.

## A portal chamber

![A panelled test chamber with two linked portals, ray traced on the calculator](media/portal.png)

`examples/portal/` ray traces a panelled test chamber with a portal on the
far wall linked to one on the left wall. A ray that enters one portal leaves
the other: the walls are at right angles, so that's just swapping the ray's
x and z. Walls on the low side of each axis (left, floor, near) are drawn
inverted, so you can tell which way you're looking through a portal. The
panel seams are one product of cosines, `(1+cos 120A)(1-cos 120B)(1-cos 120C)`,
which needs no modulo and no knowledge of which wall was hit. It's 401 bytes
in one program and takes about an hour.

```bash
./build/fxrun examples/portal/run.txt
```

`portal.py` and `variants.py` are the Python test renderers used to choose
the layout, and `model.py` mirrors the calculator program.

### The walkable native version

![Walking through the linked portals, at the calculator's real speed](media/portal-walk.gif)

`tools/portal.py` is the same idea as native code you can walk around: a room with two linked
elliptical portals, cast in the log domain, with each portal column's far view cast again from
the eye carried through the portal and composited in with 8-byte AND/OR runs. You can see a
portal through the other one, and an avatar of yourself through them. It runs at 3 to 11 frames
a second, depending on how much of the view is portal, and every frame is checked pixel for
pixel against `tools/portalmodel.py`. The GIF (`tools/portal_walk.py`) walks through portal A
twice and then looks into A to see A again inside it.

```bash
python3 tools/portal.py         # 12 poses checked exactly against the model
python3 tools/portal_walk.py    # record media/portal-walk.gif
```

## A glass ball

![A glass ball over a checkered table, showing the checks flipped through it](media/glass.png)

`examples/glass/` ray traces a solid glass ball floating over a round
checkered table. Rays that hit the ball bend going in and coming out
(Snell's law, index 1.5), so it shows the checks flipped and magnified. The
checks are the sign of `cos 300A cos 300C`, so no `Int` or `Frac` is needed,
and the final direction is left at 1/1.5 of its true length, since only its
direction matters for hitting the table. It's 415 bytes, with E = 1.5 set
beforehand (`setup.fx`), and takes about an hour.

```bash
./build/fxrun examples/glass/run.txt
```

`glass.py` is the Python test renderer and `model.py` mirrors the calculator
program.

### Rolling, worked out live

![A glass ball rolling left and right across a checkerboard, the checks moving through it](media/roll.gif)

`examples/glass/roll.py` rolls a glass ball left and right across the board
in native code at about 18 frames a second. No frames are stored: the only
picture in the ROM is the empty board. Each frame, the ball is worked out
from bit masks with the 8-byte array instructions (`andm`, `orm`, `xrm`),
which apply one operation to 8 bytes in turn: temporal SIMD, 64 pixels per
instruction.

- **Fixed offsets.** The ball moves sideways at a fixed depth, one pixel a
  frame, and a check is exactly 8 pixels wide at that depth. Each pixel
  through the glass sees a floor point at a fixed offset from the ball, so
  its colour is bit 3 of `U + pos`, XORed with a fixed bit. Here `U` is that
  floor point's x in eighths of a check.
- **Bit planes.** `U` is stored as 4 bit planes. Adding `pos` to every pixel
  at once is a carry chain:
  - bits 0–2 each take an OR (where `pos` has the bit) or an AND (where it
    hasn't);
  - bit 3 takes an XOR.
- **The rest of the ball.** Masks for where the floor shows, the black ring
  and the shadow's dither (two of them, for the column's parity) finish the
  ball. The box is rebuilt from the board each frame.
- **Moving the box.** LCD bytes are vertical, so moving the 48-column box one
  pixel moves it one byte. Its outer columns are always bare board, so
  nothing needs clearing.
- **Size.** The code is 455 bytes and the masks are 2,400 bytes. Each frame
  takes 48k to 50k cycles, padded per position to a steady 56 ms.

```bash
python3 examples/glass/roll.py --gif out.gif
```

## A block valley

![A valley of blocks with grass-fringed cliffs, ray traced on the calculator](media/valley.png)

`examples/blocks/` marches rays through a world of unit blocks: a valley with
stepped cliffs on both sides, an arch overhead and a cliff at the back. Each
ray hops from cell to cell across whichever x, y or z face is nearest (grid
traversal), and the world is a formula, not a map. Block edges are
`cos 360P>.9`, and the ragged grass fringe on each block's side is a sine
wave. It's 415 bytes, with three constants set beforehand (`setup.fx`), and
takes about six and a half hours.

```bash
./build/fxrun examples/blocks/run.txt
```

`blocks-valley.py` is the Python test renderer and `valley_model.py`
mirrors the calculator program.

## A top-down city

![A top-down city of leaning buildings with a car in the street](media/city.png)

`examples/city/` draws a top-down procedural city, the way the earliest
open-world crime games did: the camera hangs straight above the streets and
buildings lean outwards, showing their walls, the further they are from the
middle of the screen. Each block's building height is a hash of its grid
position, so the city is a formula. Each pixel's ray tests the 2 x 2 blocks
on the camera's side of its ground point (Prog 1): the part of the ray inside
a building's box comes straight from its x and y sides. Block edges, centre
lines and roof rims are all `cos 15P` tests (period 24, the block spacing).
It's 421 bytes over two programs, with three constants set beforehand
(`setup.fx`), and takes about two hours.

```bash
./build/fxrun examples/city/run.txt
```

`city.py` is the Python test renderer and `city_model.py` mirrors the
calculator program.

## The Utah teapot

![The Utah teapot with a checkerboard body, ray marched on the calculator](media/teapot.png)

`examples/teapot/` ray marches the Utah teapot on the FX-8000G, with its
shapes fitted to Martin Newell's 1975 Bezier data: the body profile as two
quadratics, the rim's lip, the lid as a cosine curve, the knob, and the
spout and handle as tubes along straight pieces through the real centre
lines. The spout thins towards its tip and is cut flat on top; the handle
is a thin tube of eight pieces. Rays are orthographic, so the march only
steps z; the spout and handle are only tested close to z = 0, on rays beside
the body. Body and lid carry a cylindrical checkerboard, the knob four
sectors, and the spout and handle bands, one per tube piece. Misses next to
hits are outline, and so are knob, spout and handle pixels next to another
part. It's three programs, 1358 bytes (88 bytes free on the FX-8000G), and
takes about 137 hours, just under six days.

```bash
./build/fxrun examples/teapot/run.txt
```

`utah.py` is the Python reference and `calc_model.py` mirrors the calculator
program statement for statement (its render matches the emulator's to within
6 pixels). `model2.py`, `teapot.py` and `model.py` are earlier teapots.

## A bouncing ball

![A checkered ball bouncing across the screen with its shadow on the floor](media/bounce.gif)

`examples/bounce/` is a bouncing, spinning checkered ball with a shadow, an
homage to the classic 16-bit-era demo. It's machine code running from the
external ROM, at about 19 frames a second on the emulator. The background
streams from ROM to the LCD 8 bytes at a time; only the 8-column groups the
ball covers are patched, as (background & mask) | ink. The bounce and the
spin are locked together, so one bounce needs only 24 prerendered images,
each with its own height. On the way back they play in reverse, with the
spin running backwards, and the horizontal position is free (one byte is one
column). Ball and shadow are stored separately, so mirrored heights share
shadows. It's 847 bytes of code and 8.4 KB of data.

```bash
python3 examples/bounce/bounce.py            # build out/rom-bounce, check frames against the model
```

```bash
./build/fxrun -d out/rom-bounce -            # run it
```

## Checkered solids in real time

![A checkered octahedron tumbling](media/octa.gif)
![A cuboctahedron with black triangles and white squares](media/cubocta.gif)
![A rhombicuboctahedron tumbling](media/rhombi.gif)

`examples/solids/` draws checkered solids live on the calculator, in machine
code from the external ROM: nothing is pre-rendered. They tumble in yaw, tilt
and roll at about 12.7 frames a second for the octahedron, 10.9 for the
cuboctahedron and 8.2 for the rhombicuboctahedron.

A 1-bit screen can't shade, so the solids are checkered instead: faces
alternate black and white, which works on any solid with four faces at every
vertex. Every edge then separates black from white and draws itself; only the
silhouette needs a line, a thin black rim where white faces meet the
background.

- **Rotation without multiplies.** Every entry of the rotation matrix is a
  product of up to three sines and cosines. Product-to-sum identities turn
  each into a sum of sines of angles like a + b - c, so the whole matrix is
  about 30 lookups in a quarter-scale sine table, and adds. Vertices are sums
  of rotated axes, and a face is visible when its normal points at you.
- **Edge flags.** Each edge toggles pixels in a buffer, and a running xor
  along each row fills it as it streams to the LCD, 8 bytes at a time. Every
  edge separates a black face from a white one and is drawn once:
  - a visible black face's edge toggles one pixel per row, so the fill paints
    the black faces;
  - a white face's silhouette edge toggles two pixels per row, so it fills as a
    line: the rim where white meets the background. The line is one pixel
    thick: a steep edge toggles at x and x + 1, a shallow one where its run
    along the row starts and where it steps to the next row.
- **No division.** The edges are walked by Bresenham, with a routine for each
  octant. The error is kept biased by the edge's height, so adding |dx| sets
  carry exactly when x must step. A black face seen almost edge-on counts as
  hidden, and its white neighbours' rims draw it as a line.
- **Solids from their normals.** A solid is its vertices and face normals; the
  faces, edges and black and white colouring are worked out from those.

The Python model mirrors the machine code's integer arithmetic, and the
emulator's screen matches it pixel for pixel, on every frame of each loop.

```bash
python3 examples/solids/solids.py            # build and check all three
```

```bash
python3 examples/solids/solids.py rhombi     # or one: octa, cubocta, rhombi
```

```bash
./build/fxrun -d out/rom-rhombicuboctahedron -   # run one (each check leaves out/rom-<solid>)
```

## Binary column renderer

![The Trogg and a Scrubbly drawn from one or two numbers per column](media/bits-sprites.gif)

`examples/bits/render.fx` (Prog 4) takes a number and draws its binary digits
as a column of dots, lowest digit at the bottom: a 1 is a dot, a 0 is a gap.
Then it moves on to the next column, so a picture is just a list of numbers.

- **Inputs:** N is the number, A the column, and C the bottom row. If M
  isn't 0, its digits carry on above N's from row C+H, for columns taller
  than one number holds.
- **Precision:** halving stays exact up to about 34 binary digits on this
  calculator (it fails by 44), so the sprites use 21 digits per number.

Two programs use it:

- **`sprites.fx`** (Prog 0) draws the Trogg and a Scrubbly at their full BBC
  Micro size from the black pixels of the real sprites: 59 columns, one or
  two numbers each (`1060608→N:7→M:Prog 4`). `generate.py` makes it from the
  sprites in steamfrak. It takes about 2 minutes of calculator time.
- **`input.fx`** (Prog 5) asks for numbers with `?`, draws each one as the
  next column, and shows the picture (press EXE for the next number).
  Typing 1023, 1023, 816, 816, 816, 816, 768, 768, … gives:

  ![FRAK! typed in as column numbers](media/bits-frak.png)

```bash
./build/fxrun examples/bits/run.txt
```

The run script types all three programs in, draws the sprites, then types
"FRAK!" into Prog 5. Together the three programs use 1249 bytes.

## Build and run

Needs Free Pascal 3.2 (`apt-get install fp-compiler`), plus `curl` and
`unzip`. Optionally ImageMagick, to turn screenshots into PNGs and GIFs.

```bash
./build.sh
```

```bash
./build/fxrun examples/doom-prog.txt
```

```bash
convert out/doom-prog.pgm out/doom-prog.png
```

`build.sh` runs `fetch.sh` the first time. That downloads the emulator's
Lazarus port (version 13) from Piotr Piatek's site and copies its core units
into `src/` and its ROM images into `rom/`. Neither is stored in this
repository: the core is Piotr Piatek's code and the ROMs are Casio's firmware.

To turn the recorded frames into an animation:

```bash
convert -delay 10 -loop 0 out/prog-frames/frame*.pgm -resize 50% -colors 2 -layers Optimize out/doom-program.gif
```

## Typing the program into a real calculator

1. Press `MODE` `2` for WRT mode, then `EXE` to open Prog 0.
2. Type each line of `examples/doom.fx`, pressing `EXE` at the end of each
   one. Skip the `#` comment lines.
   - `->` (or `→`) is the → key, `=>` (or `⇒`) is SHIFT 7, `/` (or `÷`)
     is the ÷ key, `◢` is SHIFT `:`, and `?` is SHIFT →.
   - `Range` is the RANGE key. `Plot`, `Line`, `Cls`, `Lbl` and `Goto` are
     SHIFT functions (see the key map below).
3. Press `MODE` `1` for RUN mode, then type `Prog 0` and press `EXE`.

On the emulator, the program takes 367 bytes (1446 free before, 1079 after).
That should fit in the fx-7000G's 422 steps, since each command and character
takes one step on that model, but I haven't tested it on real hardware.

## How it works

The emulator separates its CPU, display and keyboard code from its window,
so `fxrun` uses these units unchanged:
`def cpu decode exec lcd keyboard fa80`.

The repository's own code is:

- `src/fxrun.pas`: the driver. Its main loop is copied from `OnRunTimer` in
  the emulator's `main.pas`, without the debugger hooks.
- `src/comm.pas`: a stub that replaces the window-based cassette and printer
  unit. No tape or printer is attached.

## Script commands

Usage: `fxrun [-d romdir] [-s] script.txt` (use `-` to read the script from
stdin). `-s` saves the RAM back to `romdir` on exit, as the GUI does. Lines
starting with `#` are comments.

| Command | Meaning |
|---|---|
| `wait MS` | run for MS milliseconds of calculator time |
| `press KEY ...` | press keys in turn; `KEY*N` repeats a key |
| `type TEXT` | type text: program keywords (`Plot`, `Line`, `Range`, `Cls`, `Lbl`, `Goto`, `Isz`, `Dsz`, `Graph Y=`, `Abs`, `Int`, `Frac`, `Ran#`, `->` or `→`, `=>` or `⇒`, `◢`, `?`, `²`, `=` `<` `>` `<=` `>=` `<>` or `≠`, `(-)` …), digits, operators (`/` or `÷`), `,` `:` and letters (via ALPHA) |
| `program FILE` | type a program listing, pressing `EXE` after each line (open a program area in WRT mode first) |
| `shot FILE.pgm` | save the 96×64 display |
| `ascii` | print the display as text |
| `record DIR [MS]` / `record off` | save a frame every MS ms (default 100) |
| `scale N` | screenshot pixel size (default 4) |
| `hold MS` / `gap MS` | key-down time and gap after release (default 60 each) |
| `init` | memory-initialisation button |

Key names: `SHIFT ALPHA PROG LEFT RIGHT UP DOWN MODE MDISP GRAPH RANGE GT : ENG
SQRT X2 LOG LN RECIP DMS HYP SIN COS TAN NEG STO ( ) POW XROOT 0-9 DEL AC * / +
- . EXP ANS EXE OFF INIT HD`.

SHIFT functions, which press SHIFT for you: `PLOT LINE CLS ABS COMMA THEN GOTO
LBL ISZ DSZ FACTOR INT FRAC PI RAN# MCL ? DISP = <> >= <= > < PRINT ASIN ACOS
ATAN`. The map came from pressing SHIFT with every key:
[media/shift-sheet.png](media/shift-sheet.png).

## Tips for drawing on the calculator

- The graph area is 95×63 pixels, so `Range 0,94,0,0,62,0` makes one unit
  exactly one pixel. The axes then sit on the bottom and left edges; give
  them a scale (like `Yscl 10`) and they become rulers. DOOM uses
  `1,96,0,1,64,0`, which is close to one pixel and pushes the axes off-screen.
- Enter negative Range values with the (-) key (`NEG`), not minus.
- Six `EXE`s on the Range screen leave it. Pressing `RANGE` again reopens it,
  and `AC` doesn't close it.
- `Line` joins the last two plotted points, so `Plot A:Plot B:Line:Plot C:Line`
  draws two connected lines.
- A statement line that ends in `Plot` leaves the flashing pointer and an
  `X=` readout over the bottom of the screen. End it with `Line` instead.
- Graphs draw at real-calculator speed: `Graph Y=.67Abs X` takes about 3
  seconds of calculator time.
- Don't keep your own values in X or Y: `Plot` stores its coordinates there.
- There's no command to erase a point or a line, so animation means `Cls`
  and redrawing the whole frame. Line art merges where shapes overlap, so keep
  moving things apart (that's why the enemy walks off to the left).
- For input there's `?`, which stops and asks for a number on the text screen
  (you can't flip to the graph while it waits), and `Plot x,y◢`, which stops
  on the graph with a pointer you move with the arrow keys. There's no way to
  read a key while a program keeps running.
- Programs can call each other as subroutines (`Prog 1`), sharing the
  variables A–Z; the called program returns when it ends.
- In WRT mode, the program-slot cursor stays on the last slot used and wraps
  from 9 to 0, so moving to a slot means counting from where it is.
- `◢` ends a statement, like `:`, and needs something before it and after
  it on the same line. `Plot 3,31◢Y→H` works; a `◢` alone on a line, or at
  the end of one, is a syntax error.
- `Graph Y=0◢` (with y=0 off-screen) is a handy way to show the graph screen
  and wait for EXE without drawing anything.

## Credits

The emulator is by Piotr Piatek: https://pisi.com.pl/piotr433/
